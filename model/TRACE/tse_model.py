"""
EEG-conditioned target speaker extraction (TSE) on top of the frozen contrastive EEG tower.

  mixture (B, N) @ 16 kHz
    -> STFT (n_fft = win = 400, hop = 160)            (B, 201, 501)  complex, 100 frames/s
    -> compressed [magnitude, Re, Im] features        (B, 3, 501, 201)
    -> audio encoder 'STFT': dilated DenseNet (dilation 1, 2, 4, 8 along time) -> Conv2d 3x3 stride (2, 1) -> 1x1 to 2C   z_aud (B, 2, 251, C)   50 frames/s (frame m = STFT frame 2m, t = 0.02 m s)
       audio encoder 'Wav2Vec2': the frozen contrastive audio tower on the mixture waveform + a trainable projection -> z_aud (B, 1, 249, C)
         (ONE stream: wav2vec2 features have no separate phase)

  EEG (B, T, 64) -> frozen EEGTower (resample to 150 Hz, patch 8 / stride 3) -> z_eeg (B, 248, 256)  50 fps (5 s clip)

  fusion: z_fused = z_aud + CrossAttn(query = z_aud, key/value = z_eeg), one attention per stream (STFT: mag, phase; Wav2Vec2: one), sinusoidal time codes
  separator (DPRNN): the streams concatenated on the channel axis (B, S C, T) -> bottleneck -> ONE [DPRNN block] x 6 path (N channels) -> x (B, N, T) -> mask heads -> z_mask_mag, z_mask_re, z_mask_im
  latent masks (LatentMasking): magnitude gain (B, C, T) on z_aud[:, 0]; phase: the C channels are C/2 complex numbers (re, im), multiplied by a complex mask (a, b) (B, C/2, T) each
  decoder (AudioDecoder, the mirror of the encoder): [z_mag' ; z_re' ; z_im'] (B, 2C, T) -> 1x1 conv -> ConvTranspose2d 3x3 stride (2, 1) (50 -> 100 fps) -> 4 dilated dense layers (8, 4, 2, 1) -> Conv2d 3x3 -> (B, 3, 501, 201):
    the COMPRESSED magnitude |S/std|^p of the target and a complex residual
    -> Sc = mag e^{j angle(X)} + (res_re + j res_im) (the MIXTURE's phase) -> decompress S = Sc |Sc|^(1/p - 1) std -> iSTFT -> wav (B, N)
"""
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------------------------- STFT
class STFT(nn.Module):
    """Exactly invertible: Hann window, least-squares overlap-add inverse (torch.istft divides by sum w^2)."""

    def __init__(self, n_fft=400, hop=160):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    @property
    def n_bins(self):
        return self.n_fft // 2 + 1

    def forward(self, wav):                                       # (B, N) -> complex (B, F, T), T = N // hop + 1
        return torch.stft(wav.float(), self.n_fft, self.hop, self.n_fft, self.window, center=True, return_complex=True)

    def inverse(self, X, length):                                 # complex (B, F, T) -> (B, length)
        return torch.istft(X, self.n_fft, self.hop, self.n_fft, self.window, center=True, length=length)


def compress_mag(X, std, power=0.3):
    """Magnitude of the power-law compressed spectrum: |X / std|^power (the phase is unchanged). std = the mixture waveform's std (B, 1, 1)."""
    return (X.abs() / std).clamp_min(1e-8).pow(power)


def decompress_mag(mag_c, std, power=0.3):
    """Inverse of compress_mag: mag_c^(1 / power) * std."""
    return mag_c.clamp_min(0).pow(1.0 / power) * std


def decompress_complex(Sc, std, power=0.3):
    """Complex compressed spectrum -> linear spectrum: Sc * |Sc|^(1/power - 1) * std (same phase, magnitude |Sc|^(1/power) * std)."""
    return Sc * Sc.abs().clamp_min(1e-8).pow(1.0 / power - 1.0) * std


def compressed_feats(X, std, power=0.3):
    """(B, F, T) complex -> (B, 3, T, F) real: the power-law compressed spectrum as [magnitude, Re, Im], magnitude = |X / std|^power, Re / Im of Xn |Xn|^(power - 1)."""
    Xn = X / std
    mag = Xn.abs().clamp_min(1e-8).pow(power)
    Sc = Xn * mag / Xn.abs().clamp_min(1e-8)
    return torch.stack([mag, Sc.real, Sc.imag], dim=1).transpose(2, 3)


# ------------------------------------------------------------------------------------------------- encoder / decoder
class DenseLayer(nn.Module):
    """Dilated Conv2d (3x3, dilation d along time, size preserved) -> LayerNorm over the channels -> PReLU."""

    def __init__(self, c_in, c_out, d):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=(d, 1), dilation=(d, 1))
        self.norm = nn.LayerNorm(c_out)
        self.act = nn.PReLU(c_out)

    def forward(self, x):                                         # (B, c_in, T, F) -> (B, c_out, T, F)
        return self.act(self.norm(self.conv(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


class DenseEncoder(nn.Module):
    """STFT encoder: (B, 3, T, F) [compressed magnitude, Re, Im] at 100 fps -> (B, 2, T', C) at 50 fps (stream 0 = magnitude, 1 = phase latent).
    Dilated DenseNet: 4 DenseLayers (dilation 1, 2, 4, 8 along time, each sees the concatenation of the input and all earlier layers, `growth` channels each)
    -> Conv2d 3x3, stride (2, 1) (100 -> 50 fps) -> the (channel, frequency) axes are flattened and projected by a 1x1 conv to 2C."""

    def __init__(self, n_freq, C, growth=16, dilations=(1, 2, 4, 8), c_in=3):
        super().__init__()
        self.C = C
        self.layers = nn.ModuleList(DenseLayer(c_in + i * growth, growth, d) for i, d in enumerate(dilations))
        self.down = nn.Conv2d(c_in + len(dilations) * growth, growth, 3, stride=(2, 1), padding=1)
        self.proj = nn.Conv1d(growth * n_freq, 2 * C, 1)

    def forward(self, x):                                         # (B, 3, T, F) -> (B, 2, T', C)
        for layer in self.layers:
            x = torch.cat([x, layer(x)], 1)
        y = self.proj(self.down(x).transpose(2, 3).flatten(1, 2))      # (B, growth, T', F) -> (B, growth F, T') -> (B, 2C, T')
        B, _, T = y.shape
        return y.view(B, 2, self.C, T).transpose(2, 3)


class W2VAudioEncoder(nn.Module):
    """Audio encoder 'Wav2Vec2': the contrastive stage's audio tower (frozen wav2vec2 + its projection head, in the same 256-d space as the EEG
    tower), reused as is on the mixture waveform, then a small trainable projection. A SINGLE stream: wav2vec2 features carry no separate phase.

    (B, N) @ 16 kHz -> tower (B, T', d) at 50 Hz (249 frames per 5 s: receptive field 400, stride 320) -> Linear(d -> C) + LayerNorm
    -> (B, 1, T', C)."""

    def __init__(self, tower, C):
        super().__init__()
        self.tower = tower
        self.tower.requires_grad_(False)
        self.tower.eval()
        self.C = C
        d = tower.norm.normalized_shape[0]
        self.proj = nn.Linear(d, C)
        self.norm = nn.LayerNorm(C)

    def train(self, mode=True):
        super().train(mode)
        self.tower.eval()                                         # frozen: no dropout / masking in wav2vec2
        return self

    def forward(self, wav):                                       # (B, N) -> (B, 1, T', C)
        with torch.no_grad():
            f = self.tower(wav)                                   # (B, T', d)
        return self.norm(self.proj(f)).unsqueeze(1)


def _fit(y, T):                                                   # replicate the last frame if the grids differ by a frame, crop the excess
    if y.size(-1) < T:
        y = F.pad(y, (0, T - y.size(-1)), mode="replicate")
    return y[..., :T]


class AudioDecoder(nn.Module):
    """The mirror image of DenseEncoder: zm (B, S C, Tz) at 50 Hz -> (B, 3, Ts, F) -> out_mag, res_re, res_im, each (B, F, Ts) (the encoder's [magnitude, Re, Im] input channels).
    1x1 conv to growth x F channels (the encoder's projection, reversed) -> (B, growth, Tz, F) -> ConvTranspose2d 3x3, stride (2, 1) (50 -> 100 fps)
    -> 4 DenseLayers with dilation 8, 4, 2, 1 along time (the encoder's order reversed; dense concatenation, LayerNorm + PReLU) -> Conv2d 3x3 to 3 channels.
    out_mag = softplus(channel 0), the target's compressed magnitude |S / std|^p;  res_re, res_im = channels 1, 2, a complex residual (zero-init; zeros without complex_res)."""

    def __init__(self, n_freq, C, c_in=None, complex_res=True, growth=16, dilations=(8, 4, 2, 1)):
        super().__init__()
        self.n_freq, self.growth, self.complex_res = n_freq, growth, complex_res
        self.in_norm = False                                      # set by build_tse (model.dec_in_norm): parameter-free LayerNorm over the channels of the decoder input, per frame
        self.proj = nn.Conv1d(c_in or 2 * C, growth * n_freq, 1)
        self.up = nn.ConvTranspose2d(growth, growth, 3, stride=(2, 1), padding=1)           # T' -> 2 T' - 1
        self.layers = nn.ModuleList(DenseLayer(growth + i * growth, growth, d) for i, d in enumerate(dilations))
        self.out = nn.Conv2d(growth + len(dilations) * growth, 3 if complex_res else 1, 3, padding=1)
        if complex_res:                                           # the residual channels start at 0
            nn.init.zeros_(self.out.weight[1:])
            nn.init.zeros_(self.out.bias[1:])

    def forward(self, z, T):                                      # z (B, S C, Tz) -> out_mag, res_re, res_im, each (B, F, T)
        B, _, Tz = z.shape
        if self.in_norm:                                          # the decoder no longer sees the scale of z_aud * mask
            z = F.layer_norm(z.float().transpose(1, 2), (z.size(1),)).transpose(1, 2).to(z.dtype)
        y = self.proj(z).view(B, self.growth, self.n_freq, Tz).transpose(2, 3)              # (B, growth, Tz, F)
        y = self.up(y)                                            # (B, growth, 2 Tz - 1, F)
        if y.size(2) < T:                                         # the grids differ by a frame: replicate the last frame, or crop the excess
            y = torch.cat([y, y[:, :, -1:].expand(-1, -1, T - y.size(2), -1)], 2)
        y = y[:, :, :T]
        for layer in self.layers:
            y = torch.cat([y, layer(y)], 1)
        o = self.out(y).float().transpose(2, 3)                   # (B, 3 | 1, F, T)
        out_mag = F.softplus(o[:, 0])
        if not self.complex_res:
            return out_mag, torch.zeros_like(out_mag), torch.zeros_like(out_mag)
        return out_mag, o[:, 1], o[:, 2]


# ------------------------------------------------------------------------------------------------------- EEG side
def sincos_pos(pos, d, device, dtype):
    """(len(pos), d) sinusoidal position code for positions given in 50 fps frames (frame m = 0.02 m s), so cross-attention can match audio
    and EEG in time. Audio: pos = 0, 1, 2 ...; EEG: the real time of every frame (chunk offset included, see EEGTSE.encode_eeg)."""
    pos = pos.to(device=device, dtype=torch.float32)[:, None]
    T = pos.size(0)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)[:, : d // 2]
    return pe.to(dtype)


class CrossAttnFusion(nn.Module):
    """z_fused = z_aud + CrossAttn(query = z_aud, key / value = z_eeg), one attention module per stream (STFT encoder: magnitude and phase,
    so each is aligned to the EEG on its own; Wav2Vec2 encoder: a single stream). Both sequences are at 50 fps (251 audio vs 248 EEG frames: lengths need not match); sinusoidal position
    codes are added to queries and keys so attention can use time, and it is free to learn the EEG lag. Pre-LN, residual; the output
    projection is zero-initialised, so the separator starts audio-only and the EEG is learned in."""

    def __init__(self, C, d_eeg, heads=4, n_streams=2, lagband=False, lag_past=0.25, lag_future=0.75):
        super().__init__()
        self.n_streams = n_streams
        self.lagband, self.lag_past, self.lag_future = bool(lagband), float(lag_past), float(lag_future)   # lag band: audio frame at t only sees EEG frames in [t - lag_past, t + lag_future] s
        self.norm_q = nn.ModuleList(nn.LayerNorm(C) for _ in range(n_streams))
        self.norm_kv = nn.ModuleList(nn.LayerNorm(d_eeg) for _ in range(n_streams))
        self.attn = nn.ModuleList(nn.MultiheadAttention(C, heads, kdim=d_eeg, vdim=d_eeg, batch_first=True) for _ in range(n_streams))
        self.pos_q = nn.Linear(C, C, bias=False)                  # position code is projected into each side's feature space
        self.pos_k = nn.Linear(C, d_eeg, bias=False)
        for a in self.attn:
            nn.init.zeros_(a.out_proj.weight)
            nn.init.zeros_(a.out_proj.bias)

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """z_aud (B, S, T, C), z_eeg (B, Te, d_eeg) -> z_fused (B, S, T, C); with return_attn also the head-averaged attention
        weights (B, S, T, Te) (S = 2: stream 0 = magnitude, 1 = phase; S = 1: the single wav2vec2 stream; rows = audio frames, columns = EEG frames,
        each row sums to 1).
        t_eeg (Te,): start time in seconds of each EEG frame (default 0.02 * index)."""
        B, _, T, C = z_aud.shape
        Te = z_eeg.size(1)
        pos_e = torch.arange(Te) if t_eeg is None else t_eeg * 50.0
        mask = None
        if self.lagband:                                          # additive float mask (T, Te): -inf outside the band, in seconds from the real frame times
            t_e = (torch.arange(Te) * 0.02 if t_eeg is None else t_eeg).to(z_aud.device, torch.float32)
            d = t_e[None, :] - torch.arange(T, device=z_aud.device, dtype=torch.float32)[:, None] * 0.02          # EEG time - audio time
            allowed = (d >= -self.lag_past - 1e-6) & (d <= self.lag_future + 1e-6)
            allowed |= ~allowed.any(1, keepdim=True)              # a row with no EEG frame in its band (clip edge) keeps full attention instead of NaN
            mask = torch.zeros(T, Te, device=z_aud.device, dtype=z_aud.dtype).masked_fill(~allowed, float("-inf"))
        pq = self.pos_q(sincos_pos(torch.arange(T), C, z_aud.device, z_aud.dtype))
        pk = self.pos_k(sincos_pos(pos_e, C, z_aud.device, z_aud.dtype))
        outs, ws = [], []
        for i in range(self.n_streams):
            q = z_aud[:, i]
            kv = self.norm_kv[i](z_eeg)
            o, w = self.attn[i](self.norm_q[i](q) + pq, kv + pk, kv, attn_mask=mask, need_weights=return_attn, average_attn_weights=True)
            outs.append(q + o)
            ws.append(w)
        z = torch.stack(outs, dim=1)
        return (z, torch.stack(ws, dim=1)) if return_attn else z


def interp_to_audio_grid(z, t_src, T):
    """Linear interpolation of z (B, Te, D) at the source frame times t_src (Te,) s onto the audio frame grid t = 0.02 m s, m = 0..T-1 -> (B, T, D). Times outside
    the source range take the nearest frame (the 3 frames the EEG tower's unpadded patches leave at the end of a window are repeated)."""
    t_src = t_src.to(z.device, torch.float32).contiguous()
    t_dst = torch.arange(T, device=z.device, dtype=torch.float32) * 0.02
    i = torch.searchsorted(t_src, t_dst).clamp(1, t_src.numel() - 1)
    t0, t1 = t_src[i - 1], t_src[i]
    w = ((t_dst - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0, 1)[None, :, None].to(z.dtype)
    return z[:, i - 1] * (1 - w) + z[:, i] * w


class LinearFusion(nn.Module):
    """Linear fusion, one Conv1d per stream. The EEG (B, Te, d_eeg = C) is interpolated onto the audio frame grid, then per stream s
        z_cat_s = [z_aud[:, s], z_eeg]  (2 channels, T frames, C features)  ->  Conv1d(2 -> 1, kernel k) over time, shared over the C features  ->  (B, 1, T, C)
    and the streams are concatenated on the channel axis -> z_fused (B, S, T, C). The conv starts as 'audio weight 1, EEG weight 0', so the separator starts audio-only
    and the EEG is learned in. Same interface as the other fusions (no attention weights: return_attn returns None for them)."""

    def __init__(self, C, d_eeg, n_streams=2, kernel=1):
        super().__init__()
        assert C == d_eeg, f"linear fusion stacks z_aud and z_eeg as 2 channels: C ({C}) must equal d_eeg ({d_eeg})"
        self.conv = nn.ModuleList(nn.Conv1d(2, 1, kernel, padding=kernel // 2) for _ in range(n_streams))
        for c in self.conv:
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)
            c.weight.data[0, 0, kernel // 2] = 1.0

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """z_aud (B, S, T, C), z_eeg (B, Te, C), t_eeg (Te,) start times (s) of the EEG frames (default 0.02 index) -> z_fused (B, S, T, C) (and None with return_attn)."""
        B, S, T, C = z_aud.shape
        te = torch.arange(z_eeg.size(1)) * 0.02 if t_eeg is None else t_eeg
        e = interp_to_audio_grid(z_eeg, te, T)                                   # (B, T, C)
        outs = []
        for s, conv in enumerate(self.conv):
            x = torch.stack([z_aud[:, s], e], 1)                                 # (B, 2, T, C) = z_cat_s
            y = conv(x.permute(0, 3, 1, 2).reshape(B * C, 2, T))                 # (B C, 1, T)
            outs.append(y.view(B, C, 1, T).permute(0, 2, 3, 1))                  # (B, 1, T, C)
        z = torch.cat(outs, 1)
        return (z, None) if return_attn else z


# ---- OLD pair head (pair_feat = 'cos'; trained runs/tse_STFT_final_linear_pair-adv2 and the pair_ce runs before it). Kept as a comment: uncomment this class and the 'cos' branch in
# ---- EEGTSE.__init__ to evaluate or retrain those checkpoints. EEGTSE.forward's old 'cos' path is still in place.
# class PairHead(nn.Module):
#     """Paired / unpaired classifier on the time-locked coupling between the EEG and the MIXTURE, in the frozen contrastive embedding space (loss 'sisdr+pair_ce').
#     The frozen contrastive audio tower (wav2vec2 + its projection head, no trainable part) embeds the mixture; the frozen EEG tower's output z_eeg is put on the same 50 fps grid by its frame times; the
#     coupling c_m is the frame-wise cosine between the two, each time-centred, averaged over time. logit = a * c_m + b (the two scalars are the only parameters); > 0 = the EEG goes with this mixture.
#     It needs neither the separator's output nor any other EEG: the unpaired EEG only provides the negative TRAINING rows. The input is detached: the BCE trains a and b and nothing else."""
#
#     def __init__(self, audio_tower, a=19.0, b=-0.6, fused_dim=None, n_streams=2, hidden=64):
#         super().__init__()
#         self.tower = audio_tower
#         self.tower.requires_grad_(False)
#         self.tower.eval()
#         self.a, self.b = nn.Parameter(torch.tensor(float(a))), nn.Parameter(torch.tensor(float(b)))     # init from the measured statistics: paired +0.065, unpaired ~0, spread ~0.06 -> a = d_mean / var, b = -a * mid
#         self.n_streams, self.f_out = n_streams, None
#         if fused_dim is not None:                                 # pair_e2e: a learned term on the fused latent z_fused (B, S, Tz, C): per stream LayerNorm + Linear, mean over time, concat, MLP -> 1
#             self.f_norm = nn.ModuleList(nn.LayerNorm(fused_dim) for _ in range(n_streams))
#             self.f_proj = nn.ModuleList(nn.Linear(fused_dim, hidden) for _ in range(n_streams))
#             self.f_out = nn.Sequential(nn.GELU(), nn.Linear(n_streams * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
#             nn.init.zeros_(self.f_out[-1].weight)                 # zero-init: the head starts exactly as the cosine head (a c + b)
#             nn.init.zeros_(self.f_out[-1].bias)
#
#     def train(self, mode=True):
#         super().train(mode)
#         self.tower.eval()                                         # frozen: no dropout / masking in wav2vec2
#         return self
#
#     def coupling(self, wav_mix, z_eeg, t_eeg, mix_rep=1):
#         """wav_mix (B, N), z_eeg (B, Te, d), t_eeg (Te,) -> (B,) mean over time of the frame-wise cosine between tower(wav_mix) and z_eeg, both centred over time. mix_rep > 1: the batch is
#         mix_rep copies of the same B / mix_rep mixtures (the attended, swapped and unpaired rows of a window share one), so only the first block goes through wav2vec2."""
#         with torch.no_grad():
#             B = wav_mix.size(0)
#             a = self.tower(wav_mix[:B // mix_rep].detach().float()).float()           # (B / mix_rep, Ta, d) 50 fps
#             a = a.repeat(mix_rep, 1, 1)                                                # (B, Ta, d)
#             e = interp_to_audio_grid(z_eeg.detach().float(), t_eeg, a.size(1))         # (B, Ta, d) the EEG on the audio frame grid (real frame times)
#             a, e = F.normalize(a - a.mean(1, keepdim=True), dim=-1), F.normalize(e - e.mean(1, keepdim=True), dim=-1)
#             return (a * e).sum(-1).mean(1)
#
#     def fused_logit(self, z_fused):
#         """z_fused (B, S, Tz, C) -> (B,): the learned term of the logit (magnitude and phase streams, each projected and mean-pooled over time). NOT detached."""
#         h = torch.cat([self.f_proj[s](self.f_norm[s](z_fused[:, s].float())).mean(1) for s in range(self.n_streams)], -1)
#         return self.f_out(h).squeeze(-1)
#
#     def forward(self, wav_mix, z_eeg, t_eeg, mix_rep=1, z_fused=None):          # -> (B,) logit
#         logit = self.a * self.coupling(wav_mix, z_eeg, t_eeg, mix_rep) + self.b
#         return logit + self.fused_logit(z_fused) if (self.f_out is not None and z_fused is not None) else logit


class PairHeadSeq(nn.Module):
    """Paired / unpaired classifier on the GLOBAL EEG-audio coupling (the only pair head), both in the frozen contrastive embedding space.
    c_mix = mean_t cos(w2v(mixture)(t), z_eeg(t)) and c_y = mean_t cos(w2v(y)(t), z_eeg(t)), y the separator's output (detached). Per-frame cosines of the time-centred embeddings
    (the EEG is interpolated onto the audio's 50 fps grid), then AVERAGED over frames: the alignment is treated as a global property of the window, not a frame-level one.
    Features (B, 3) = [c_mix, c_y, c_y - c_mix], NOT rescaled (the first layer finds the scale). Classifier: logit = Linear(Dropout(GELU(Linear(3 -> hidden)))).
    z_eeg is not detached (the BCE trains the head and the EEG MLP); the audio tower is frozen."""

    def __init__(self, audio_tower, hidden=32, dropout=0.0, fused_dim=None, n_streams=2, fused_hidden=32, fused_detach=False):
        super().__init__()
        self.tower = audio_tower
        self.tower.requires_grad_(False)
        self.tower.eval()
        self.seq_fc1 = nn.Linear(3, hidden)
        self.drop = nn.Dropout(dropout)                              # on the hidden vector before seq_out (training only)
        self.seq_out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.seq_out.bias)                            # logit 0 (p = 0.5) for a zero input; default init of the weights so fc1 gets gradient from step 0
        self.fused_dim, self.fused_detach, self.n_streams = fused_dim, bool(fused_detach), n_streams
        if fused_dim is not None:                                    # optional z_fused input (B, S, Tz, C): per stream LayerNorm + Linear, mean over time, concat -> Linear to `hidden`, added to the cosine features' hidden pre-activation
            self.fz_norm = nn.ModuleList(nn.LayerNorm(fused_dim) for _ in range(n_streams))
            self.seq_fz_proj = nn.ModuleList(nn.Linear(fused_dim, fused_hidden) for _ in range(n_streams))
            self.seq_fz_out = nn.Linear(n_streams * fused_hidden, hidden)
            nn.init.zeros_(self.seq_fz_out.weight)                   # zero-init: the head starts exactly as the cosine-only head
            nn.init.zeros_(self.seq_fz_out.bias)

    def train(self, mode=True):
        super().train(mode)
        self.tower.eval()
        return self

    @staticmethod
    def _cos_seq(a, e):
        """a, e (B, Ta, d) -> (B,): frame-wise cosine of the time-centred embeddings, averaged over the frames."""
        a, e = F.normalize(a - a.mean(1, keepdim=True), dim=-1), F.normalize(e - e.mean(1, keepdim=True), dim=-1)
        return (a * e).sum(-1).mean(1)

    def features(self, wav_mix, wav_y, z_eeg, t_eeg, mix_rep=1):
        """wav_mix, wav_y (B, N), z_eeg (B, Te, d), t_eeg (Te,) -> (B, 3) = [c_mix, c_y, c_y - c_mix] (time-averaged cosines, unscaled). mix_rep > 1: the mixtures repeat, so only the first block goes through
        wav2vec2; y_ungated differs per row (it depends on the EEG), so it is embedded for every row."""
        B = wav_mix.size(0)
        with torch.no_grad():
            a_mix = self.tower(wav_mix[:B // mix_rep].detach().float()).float().repeat(mix_rep, 1, 1)       # (B, Ta, d) 50 fps
            a_y = self.tower(wav_y.detach().float()).float()                                               # (B, Ta, d)
        T = min(a_mix.size(1), a_y.size(1))
        e = interp_to_audio_grid(z_eeg.float(), t_eeg, T)                                                  # (B, T, d): NOT detached, the BCE reaches the trainable EEG MLP in front of the frozen tower
        c_mix, c_y = self._cos_seq(a_mix[:, :T], e), self._cos_seq(a_y[:, :T], e)
        return torch.stack([c_mix, c_y, c_y - c_mix], 1)       # (B, 3)

    def fused_term(self, z_fused):
        """z_fused (B, S, Tz, C) -> (B, hidden): per stream LayerNorm + Linear, mean over time, concat, Linear. fused_detach: the BCE does not reach the separator through z_fused."""
        z = z_fused.detach() if self.fused_detach else z_fused
        h = torch.cat([self.seq_fz_proj[s](self.fz_norm[s](z[:, s].float())).mean(1) for s in range(self.n_streams)], -1)
        return self.seq_fz_out(h)

    def forward(self, wav_mix, wav_y, z_eeg, t_eeg, mix_rep=1, z_fused=None):          # -> (B,) logit
        f = self.features(wav_mix, wav_y, z_eeg, t_eeg, mix_rep)
        h = self.seq_fc1(f)                                                      # (B, 3) -> (B, hidden)
        if self.fused_dim is not None and z_fused is not None:
            h = h + self.fused_term(z_fused)
        return self.seq_out(self.drop(F.gelu(h))).squeeze(-1)                    # -> dropout -> Linear -> (B,)


class FiLMFusion(nn.Module):
    """FiLM fusion: the EEG is the CONDITION, the mixture's audio latent is the INPUT that gets modulated:
        z_fused = z_aud * (1 + gamma(EEG)) + beta(EEG),    (gamma, beta) per stream, channel and frame.
    The EEG (B, Te, d_eeg) is LayerNorm + Linear to C, aligned to the audio frame grid (each audio frame takes the EEG frame nearest in time, from the real
    EEG frame times, so 5 s chunks of longer windows stay on the right clock), passed through a depthwise lag conv (k = 31 frames = +-300 ms at 50 fps, the
    cortical response follows the audio by a few hundred ms) with a residual, and a 1x1 conv gives gamma and beta for all streams. That conv is zero-initialised,
    so the separator starts audio-only and the EEG is learned in. Same interface as CrossAttnFusion (no attention weights: return_attn returns None for them)."""

    def __init__(self, C, d_eeg, n_streams=2, lag_kernel=31):
        super().__init__()
        self.n_streams, self.C = n_streams, C
        self.norm = nn.LayerNorm(d_eeg)
        self.proj = nn.Linear(d_eeg, C)
        self.lag = nn.Conv1d(C, C, lag_kernel, padding=lag_kernel // 2, groups=C)
        self.mix = nn.Conv1d(C, C, 1)
        self.act = nn.GELU()
        self.film = nn.Conv1d(C, n_streams * 2 * C, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """z_aud (B, S, T, C), z_eeg (B, Te, d_eeg), t_eeg (Te,) start times in s of the EEG frames -> z_fused (B, S, T, C) (and None with return_attn)."""
        B, S, T, C = z_aud.shape
        h = self.proj(self.norm(z_eeg))                                        # (B, Te, C)
        te = (torch.arange(h.size(1)) * 0.02 if t_eeg is None else t_eeg).to(h.device)
        ta = torch.arange(T, device=h.device) * 0.02                           # audio frame m sits at t = 0.02 m s
        idx = (ta[:, None] - te[None, :]).abs().argmin(1)                      # nearest EEG frame in time, (T,)
        h = h[:, idx].transpose(1, 2)                                          # (B, C, T) on the audio frame grid
        h = h + self.mix(self.act(self.lag(h)))
        gb = self.film(h).view(B, S, 2, C, T)
        gamma, beta = gb[:, :, 0].transpose(2, 3), gb[:, :, 1].transpose(2, 3) # (B, S, T, C)
        z = z_aud * (1 + gamma) + beta
        return (z, None) if return_attn else z


# -------------------------------------------------------------------------------------------------------- DPRNN
def chunk(x, K, P):
    """(B, N, T) -> (B, N, K, S): chunks of K frames, hop P, zero padded by P on the left and >= P on the right. Returns (chunks, L)."""
    B, N, T = x.shape
    right = P + (P - (T + 2 * P - K) % P) % P
    xp = F.pad(x, (P, right))
    L = xp.size(-1)
    c = F.unfold(xp.unsqueeze(-1), (K, 1), stride=(P, 1))         # (B, N*K, S)
    return c.reshape(B, N, K, -1), L


def overlap_add(y, T, K, P, L):
    """Inverse of chunk(): (B, N, K, S) -> (B, N, T); K must be a multiple of P so every kept frame is covered K/P times."""
    B, N, _, S = y.shape
    o = F.fold(y.reshape(B, N * K, S), (L, 1), (K, 1), stride=(P, 1))   # (B, N, L, 1)
    return o.squeeze(-1)[..., P:P + T] / (K // P)


class DPRNNBlock(nn.Module):
    def __init__(self, N, H):
        super().__init__()
        self.intra = nn.LSTM(N, H, batch_first=True, bidirectional=True)
        self.intra_fc = nn.Linear(2 * H, N)
        self.intra_norm = nn.GroupNorm(1, N)
        self.inter = nn.LSTM(N, H, batch_first=True, bidirectional=True)
        self.inter_fc = nn.Linear(2 * H, N)
        self.inter_norm = nn.GroupNorm(1, N)

    def forward(self, x):                                         # (B, N, K, S)
        B, N, K, S = x.shape
        y = x.permute(0, 3, 2, 1).reshape(B * S, K, N)            # intra-chunk: sequence over K
        y = self.intra_fc(self.intra(y)[0]).reshape(B, S, K, N).permute(0, 3, 2, 1)
        x = x + self.intra_norm(y)
        y = x.permute(0, 2, 3, 1).reshape(B * K, S, N)            # inter-chunk: sequence over S
        y = self.inter_fc(self.inter(y)[0]).reshape(B, K, S, N).permute(0, 3, 1, 2)
        return x + self.inter_norm(y)


class DPRNN(nn.Module):
    """Separator: z_fused (B, S, Tz, C) -> the S streams concatenated on the channel axis (B, S C, Tz) -> GroupNorm -> 1x1 conv to N -> n_blocks DPRNN blocks -> x (B, N, Tz)
    -> the mask heads, returning the masks of the latents:
      z_mask_mag (B, C, Tz):  act(mag_head(x)), a real gain on the magnitude latent
      z_mask_re, z_mask_im (B, C/2, Tz):  (a, b) = (1 + head, head) of phase_head(x), a complex multiplier on the C / 2 complex pairs of the phase latent (identity at init);
                                          phase_norm: (a, b) / |(a, b)|, a pure rotation.
    A single-stream (Wav2Vec2) encoder has no phase latent: z_mask_re = z_mask_im = None."""

    def __init__(self, C, N, H, K, n_blocks, n_streams=2, head_act="sigmoid", phase_norm=True):
        super().__init__()
        assert K % 2 == 0 and C % 2 == 0 and head_act in ("sigmoid", "sigmoid2", "none", "relu")
        self.K, self.P, self.phase_norm = K, K // 2, phase_norm
        self.grad_ckpt = False                                    # set by build_tse (model.grad_ckpt): recompute each DPRNN block's forward in backward (training only): less activation memory, ~ +1 block forward of compute
        self.act = {"sigmoid": torch.sigmoid, "sigmoid2": lambda t: 2.0 * torch.sigmoid(t), "none": lambda t: t, "relu": torch.relu}[head_act]       # sigmoid2: gain in (0, 2), 1 at init
        self.bottleneck = nn.Sequential(nn.GroupNorm(1, n_streams * C), nn.Conv1d(n_streams * C, N, 1))
        self.blocks = nn.ModuleList(DPRNNBlock(N, H) for _ in range(n_blocks))
        self.mag_head = nn.Sequential(nn.PReLU(), nn.Conv1d(N, C, 1))
        self.phase_head = nn.Sequential(nn.PReLU(), nn.Conv1d(N, C, 1)) if n_streams == 2 else None
        if self.phase_head is not None:
            nn.init.zeros_(self.phase_head[1].weight)
            nn.init.zeros_(self.phase_head[1].bias)

    def forward(self, z_fused):
        Tz = z_fused.size(2)
        x = self.bottleneck(z_fused.transpose(2, 3).flatten(1, 2))      # (B, N, Tz)
        for blk in self.blocks:
            xc, L = chunk(x, self.K, self.P)
            y = torch.utils.checkpoint.checkpoint(blk, xc, use_reentrant=False) if (self.grad_ckpt and self.training and torch.is_grad_enabled()) else blk(xc)
            x = overlap_add(y, Tz, self.K, self.P, L)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            z_mask_mag = self.act(self.mag_head(x))                    # (B, C, Tz)
            if self.phase_head is None:
                return z_mask_mag, None, None
            ab = self.phase_head(x)                                    # (B, C, Tz)
            z_mask_re, z_mask_im = 1.0 + ab[:, :ab.size(1) // 2], ab[:, ab.size(1) // 2:]
            if self.phase_norm:
                r = (z_mask_re ** 2 + z_mask_im ** 2 + 1e-8).sqrt()
                z_mask_re, z_mask_im = z_mask_re / r, z_mask_im / r
        return z_mask_mag, z_mask_re, z_mask_im


class LatentMasking(nn.Module):
    """Masks the encoder latents -> zm (B, S C, Tz) = [mag' ; re' ; im'], the decoder input. No parameters.
      mag' = z_aud_mag * z_mask_mag                                  (B, C, Tz)   gain
      (re' + j im') = (z_aud_re + j z_aud_im)(z_mask_re + j z_mask_im)  (B, C/2, Tz) each   complex multiply
    Without a phase latent (z_aud_re is None) only mag' is returned."""

    def forward(self, z_aud_mag, z_aud_re, z_aud_im, z_mask_mag, z_mask_re, z_mask_im):
        zs = [z_aud_mag * z_mask_mag]
        if z_aud_re is not None:
            zs += [z_aud_re * z_mask_re - z_aud_im * z_mask_im, z_aud_re * z_mask_im + z_aud_im * z_mask_re]
        return torch.cat(zs, 1)


# ----------------------------------------------------------------------------------------------------------- model
class EEGProjMLP(nn.Module):
    """Trainable 2-layer MLP on the raw EEG channels (per time step), in FRONT of the frozen EEG tower: x + Linear(GELU(Linear(x))). The last layer is zero-initialised, so it starts as the identity
    (the tower sees the EEG it was trained on) and learns to reshape the input, e.g. to make noise / zero inputs distinguishable from real EEG."""
    def __init__(self, ch=64, hidden=128):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(ch, hidden), nn.Linear(hidden, ch)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, x):                                         # (B, T, ch)
        return x + self.fc2(F.gelu(self.fc1(x)))


class EEGTSE(nn.Module):
    def __init__(self, eeg_tower, d_eeg=256, n_fft=400, hop=160, C=256, N=128, H=128, K=16, n_blocks=6,
                 freeze_eeg=True, power=0.3, attn_heads=4, eeg_chunk_s=5.0, audio_encoder="STFT", audio_tower=None, fusion="cross_attn", fuse_kernel=1,
                 enable_lagband=False, lag_past=0.25, lag_future=0.75, pair_gate=False, hard_gate_eval=False, head_act="sigmoid", phase_norm=True, complex_res=True, pair_audio_tower=None, pair_dropout=0.0, pair_zfused="off", pair_gate_detach=False, eeg_mlp=False, eeg_mlp_hidden=128, n_eeg_ch=64):
        """Pipeline: STFT -> DenseEncoder (z_aud) -> fusion with the EEG -> DPRNN (the masks of the latents) -> LatentMasking (zm) -> AudioDecoder (the mirror of DenseEncoder: magnitude + complex residual)
        -> out_mag e^{j mixture phase} + residual -> decompress -> iSTFT. Pair head (loss sisdr+pair_*): a classifier on (mixture, the open output, EEG) whose sigmoid gates BOTH the magnitude mask and the complex residual, g = 0 = the mixture.
        fusion: 'cross_attn' | 'film' | 'linear' (LinearFusion, time kernel fuse_kernel). enable_lagband (cross_attn only): attention restricted to EEG frames within [-lag_past, +lag_future] s of each audio frame.  audio_encoder: 'STFT' (DenseEncoder, trained from scratch) | 'Wav2Vec2' (frozen audio_tower, see load_audio_tower).
"""
        super().__init__()
        assert audio_encoder in ("STFT", "Wav2Vec2"), f"audio_encoder must be 'STFT' or 'Wav2Vec2', got {audio_encoder!r}"
        assert fusion in ("cross_attn", "film", "linear"), f"fusion must be 'cross_attn', 'film' or 'linear', got {fusion!r}"
        self.fusion = fusion
        self.force_gate = None                                    # diagnostic (eval_tse): 1.0 / 0.0 forces the mask gate open / closed; None = the classifier decides
        self.out_norm = False                                     # set by build_tse (model.out_norm): the decoder's output scale is fixed per window, see forward
        self.g_min = 0.0                                          # affine floor of the gate: g = g_min + (1 - g_min) sigmoid(logit) (set from model.g_min; 0 = off)
        self.gate_threshold = 0.5                                 # hard gate: open iff p >= gate_threshold (settable, e.g. by eval_tse.py --gate_threshold)
        self.hard_gate_eval = bool(hard_gate_eval)                # in eval mode the mask gate is binarised: g = 1 if p >= 0.5 else 0 (training always uses the soft p)
        self.eeg_proj = EEGProjMLP(n_eeg_ch, eeg_mlp_hidden) if eeg_mlp else None   # trainable 2-layer MLP in front of the frozen EEG tower
        self.pair_gate_detach = bool(pair_gate_detach)            # True: the gate g carries no gradient (SI-SDR / adv do not train the head, only the BCE does); False: every loss term reaches the head through g
        self.pair_gate = bool(pair_gate)                          # off by default: no extra parameters, checkpoints and outputs are unchanged
        self.audio_encoder = audio_encoder
        self.eeg_chunk_s = float(eeg_chunk_s)                     # window length the EEG tower was trained on; longer inputs are cut into chunks of this
        self.eeg_tower, self.freeze_eeg, self.power = eeg_tower, freeze_eeg, power
        if freeze_eeg:
            for p in self.eeg_tower.parameters():
                p.requires_grad_(False)
            self.eeg_tower.eval()
        self.stft = STFT(n_fft, hop)
        F_ = self.stft.n_bins
        if audio_encoder == "STFT":
            self.enc = DenseEncoder(F_, C)                        # (B, 3, T, F) -> (B, 2, T', C)
        else:
            assert audio_tower is not None, "audio_encoder='Wav2Vec2' needs the audio tower (load_audio_tower)"
            self.enc = W2VAudioEncoder(audio_tower, C)            # frozen contrastive audio tower + trainable projection, (B, N) -> (B, 1, T', C)
        S = self.n_streams = 2 if audio_encoder == "STFT" else 1   # STFT: magnitude and phase streams; Wav2Vec2: one stream
        self.fuse = {"cross_attn": lambda: CrossAttnFusion(C, d_eeg, attn_heads, S, enable_lagband, lag_past, lag_future), "film": lambda: FiLMFusion(C, d_eeg, S),
                     "linear": lambda: LinearFusion(C, d_eeg, S, fuse_kernel)}[fusion]()
        assert not self.pair_gate or pair_audio_tower is not None, "pair_gate needs the frozen contrastive audio tower (pair_audio_tower, see load_audio_tower)"
        assert pair_zfused in ("off", "detach", "grad"), f"pair_zfused must be 'off', 'detach' or 'grad', got {pair_zfused!r}"
        self.pair_zfused = pair_zfused if self.pair_gate else "off"   # z_fused as an input of the pair head: 'detach' = BCE trains only the head (and eeg_proj through z_eeg), 'grad' = BCE also reaches fuse / enc
        self.pair_head = PairHeadSeq(pair_audio_tower, dropout=pair_dropout, fused_dim=C if self.pair_zfused != "off" else None, n_streams=S, fused_detach=self.pair_zfused == "detach") if self.pair_gate else None
        self.dprnn = DPRNN(C, N, H, K, n_blocks, S, head_act, phase_norm)       # fused latents -> z_mask_mag, z_mask_re, z_mask_im
        self.latent_mask = LatentMasking()                                      # latents x masks -> zm
        self.dec = AudioDecoder(F_, C, c_in=S * C, complex_res=complex_res)   # zm -> out_mag, res_re, res_im

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_eeg:
            self.eeg_tower.eval()                                 # keep dropout / norm of the frozen tower off
        return self

    def gate(self, logit):
        """(B,) pair-head logit -> (B,) gate g in [0, 1] applied to the magnitude mask and the complex residual. force_gate (diagnostic) overrides it; in eval mode with hard_gate_eval
        g = 1 if p >= gate_threshold else 0; otherwise the soft g = g_min + (1 - g_min) p, p = sigmoid(logit). pair_gate_detach: g carries no gradient (only the BCE trains the head)."""
        if self.force_gate is not None:
            return torch.full_like(logit, float(self.force_gate))
        p = torch.sigmoid(logit.float())
        g = (p >= self.gate_threshold).float() if (self.hard_gate_eval and not self.training) else self.g_min + (1.0 - self.g_min) * p
        return g.detach() if self.pair_gate_detach else g

    FROZEN_PREFIX = "enc.tower.w2v."                              # the frozen wav2vec2 weights (hundreds of MB): not saved, rebuilt from the HF id
    FROZEN_PREFIXES = ("enc.tower.w2v.", "pair_head.tower.w2v.")  # the Wav2Vec2 audio encoder's and the pair head's copy

    def light_state_dict(self):
        """state_dict without the frozen wav2vec2 backbone (Wav2Vec2 audio encoder), so epoch checkpoints stay small."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.FROZEN_PREFIXES)}

    def load_light_state_dict(self, sd):
        res = self.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if not k.startswith(self.FROZEN_PREFIXES)] + list(res.unexpected_keys)
        assert not bad, f"checkpoint does not match the model: {bad[:6]}"
        return res

    def _tower(self, eeg, subject):
        if self.freeze_eeg and self.eeg_proj is None:
            with torch.no_grad():
                return self.eeg_tower(eeg, subject)
        return self.eeg_tower(eeg, subject)                       # frozen weights, but the graph is kept so the gradient reaches eeg_proj

    def encode_eeg(self, eeg, subject):
        """eeg (B, T, 64) -> (z_eeg (B, Te, d_eeg), t_eeg (Te,)). Input longer than eeg_chunk_s is cut into NON-OVERLAPPING chunks of eeg_chunk_s
        (the length the tower was trained on), each is encoded on its own and the representations are concatenated along time (a 10 s
        input gives 2 x 248 = 496 frames). t_eeg = start time (s) of every frame: chunk offset + 0.02 x frame, so the gaps the tower's
        unpadded patches leave at each chunk end do not accumulate into a drift against the audio frames."""
        if self.eeg_proj is not None:
            eeg = self.eeg_proj(eeg.float())
        n = int(round(self.eeg_chunk_s * getattr(self.eeg_tower, "eeg_sr", 64)))
        if eeg.size(1) <= n:
            z = self._tower(eeg, subject)
            return z, torch.arange(z.size(1), device=z.device) * 0.02
        parts, times = [], []
        for c, x in enumerate(eeg.split(n, dim=1)):
            z = self._tower(x, subject)
            parts.append(z)
            times.append(c * self.eeg_chunk_s + torch.arange(z.size(1), device=z.device) * 0.02)
        return torch.cat(parts, dim=1), torch.cat(times)

    def forward(self, mix, eeg, subject, return_spec=False, return_attn=False, return_pair=False, mix_rep=1):
        """mix (B, N) float, eeg (B, T, 64), subject (B,) global ids -> wav (B, N); optionally (wav, S, attn, pair_logit): S the complex estimate (B, F, Ts),
        attn the cross-attention weights (B, S, Tz, Te), pair_logit (B,) the paired / unpaired logit of the EEG-mixture coupling (only with pair_gate=True).
        mix_rep: the batch holds mix_rep copies of the same mixtures (the rows are blocks of the same mixtures), so the pair head embeds each mixture once. Training passes mix_rep=1: each forward chunk holds each mixture once.
        The returned wav / S are GATED (pair_gate): see EEGTSE.gate."""
        N_samp = mix.size(-1)
        with torch.autocast(mix.device.type, enabled=False):
            X = self.stft(mix)                                    # (B, F, Ts) complex
            std = mix.float().std(-1).clamp_min(1e-5)[:, None, None]
            x_mag = compress_mag(X, std, self.power)              # (B, F, Ts) the mixture's compressed magnitude
            x_phase = X.angle()                                   # (B, F, Ts)
            feats = compressed_feats(X, std, self.power) if self.audio_encoder == "STFT" else None     # (B, 3, Ts, F)

        # encode + fuse
        z_eeg, t_eeg = self.encode_eeg(eeg, subject)              # (B, Te, d_eeg) frozen tower, 50 fps; > eeg_chunk_s: chunked + concatenated
        z_aud = self.enc(feats if feats is not None else mix.float())   # (B, S, Tz, C), 50 fps: STFT [magnitude, phase] | Wav2Vec2 one stream
        fused = self.fuse(z_aud, z_eeg, return_attn, t_eeg)
        z_fused, attn = fused if return_attn else (fused, None)   # (B, S, Tz, C)
        seq_head = self.pair_gate                                 # the head needs the separator's open output: its logit is computed after the decoder, then it gates the output
        pair_logit = None

        # separator -> masks -> masked latent
        z_mask_mag, z_mask_re, z_mask_im = self.dprnn(z_fused)    # (B, C, Tz), (B, C/2, Tz), (B, C/2, Tz)
        za = z_aud.float().transpose(2, 3)                        # (B, S, C, Tz)
        z_aud_mag = za[:, 0]                                      # (B, C, Tz)
        z_aud_re, z_aud_im = za[:, 1].chunk(2, 1) if self.n_streams == 2 else (None, None)    # (B, C/2, Tz) each
        zm = self.latent_mask(z_aud_mag, z_aud_re, z_aud_im, z_mask_mag, z_mask_re, z_mask_im)   # (B, S C, Tz) = [mag' ; re' ; im']

        # decoder: zm -> magnitude and complex residual
        out_mag, res_re, res_im = self.dec(zm, x_mag.size(-1))    # (B, F, Ts) each
        if self.out_norm:                                         # remove the decoder's global scale freedom: out_mag has the mean level of the mixture's compressed magnitude (per window); the residual shares the factor
            s = x_mag.mean((1, 2), keepdim=True) / out_mag.mean((1, 2), keepdim=True).clamp_min(1e-8)
            out_mag, res_re, res_im = out_mag * s, res_re * s, res_im * s

        with torch.autocast(mix.device.type, enabled=False):
            if seq_head:                                          # the head reads the OPEN (ungated) output, detached: no graph is kept for it
                with torch.no_grad():
                    w_open = self.stft.inverse(decompress_complex(torch.complex(out_mag * torch.cos(x_phase) + res_re, out_mag * torch.sin(x_phase) + res_im), std, self.power), N_samp)
            else:
                final_real = out_mag * torch.cos(x_phase) + res_re    # (B, F, Ts) CMGAN-style: magnitude with the mixture's phase + a complex residual
                final_imag = out_mag * torch.sin(x_phase) + res_im
                S = decompress_complex(torch.complex(final_real, final_imag), std, self.power)
                wav = self.stft.inverse(S, N_samp)
        if seq_head:                                              # classifier on (mixture, open output, EEG) -> gate g on BOTH the magnitude mask and the complex residual
            pair_logit = self.pair_head(mix.float(), w_open.float(), z_eeg, t_eeg, mix_rep, z_fused if self.pair_zfused != "off" else None).float()       # (B,)
            g = self.gate(pair_logit)[:, None, None]              # (B, 1, 1); g = 0 gives exactly the mixture
            with torch.autocast(mix.device.type, enabled=False):
                mag_g = x_mag + g * (out_mag - x_mag)             # magnitude pulled to the mixture's by 1 - g
                S = decompress_complex(torch.complex(mag_g * torch.cos(x_phase) + g * res_re, mag_g * torch.sin(x_phase) + g * res_im), std, self.power)       # residual scaled by g too
                wav = self.stft.inverse(S, N_samp)
        out = [wav] + ([S] if return_spec else []) + ([attn] if return_attn else []) + ([pair_logit] if return_pair else [])
        return out[0] if len(out) == 1 else tuple(out)


def load_audio_tower(ckpt_path, audio_sr, device="cpu"):
    """Frozen audio tower (wav2vec2 + projection head) from a contrastive checkpoint (the `enc.audio_tower.*` weights), built from the checkpoint's
    own model config (backbone, layer mix, power law, d). audio_sr: sampling rate of the waveforms fed to it (the dataset's `audio_sr`).
    The wav2vec2 backbone is taken from the checkpoint when it holds it, otherwise from the HF id (HF_HUB_OFFLINE needs it cached)."""
    from model.TRACE.audio_encoder import Wav2Vec2Encoder
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]["model"]
    pre = "enc.audio_tower."
    sd = {k[len(pre):]: v for k, v in ck["model"].items() if k.startswith(pre)}
    tower = Wav2Vec2Encoder(d=cfg["d"], pretrained=cfg["audio_backbone"], in_sr=audio_sr, freeze=True,
                            layer=cfg.get("audio_layer", "last4"), power_law=cfg.get("audio_power_law", 1.0))
    res = tower.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith("w2v.")] + list(res.unexpected_keys)
    assert not bad, f"audio tower does not match the checkpoint: {bad[:6]}"
    tower.requires_grad_(False)
    return tower.to(device).eval()


def load_eeg_tower(ckpt_path, eeg_sr, device="cpu"):
    """Frozen EEG tower from a contrastive checkpoint (the `enc.eeg_tower.*` weights of best.pt / last.pt).
    eeg_sr: sampling rate of the EEG arrays (the dataset's `eeg_sr`, 64 for the joint map). Returns (tower, config dict)."""
    from model.TRACE.contrastive_encoders import EEGTower
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]["model"]
    pre = "enc.eeg_tower."
    sd = {k[len(pre):]: v for k, v in ck["model"].items() if k.startswith(pre)}
    n_subjects = sd["subj_w"].size(0) if "subj_w" in sd else sd["subj_emb"].size(0) if "subj_emb" in sd else 0
    mode = "embedding" if "subj_emb" in sd else "matrix"                  # inferred from the weights: old checkpoints have no subject_mode
    tower = EEGTower(eeg_sr=eeg_sr, d=cfg["d"], d_c=cfg["d_c"], n_adcblocks=cfg["n_adcblocks"],
                     n_subjects=n_subjects, subj_layer=cfg["subject_layer"], subj_dim=cfg["subject_dim"], subj_mode=mode, patch_norm=cfg.get("patch_norm", "group"))
    tower.load_state_dict(sd, strict=True)
    return tower.to(device).eval(), ck["config"]
