"""EEG-audio fusion modules of the TSE separator (cross-attention, linear, FiLM, temporal FiLM). All work on the encoder's fast-rate latent z_aud (B, 1, Tf, C); the EEG (50 fps) is put on the fast grid inside."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.trace.audio_modules import RateCompressor


def sincos_pos(pos, d, device, dtype):
    """
    Sinusoidal position code for positions given in 50 fps frames (frame m = 0.02 m s), so cross-attention can match audio and EEG in time.
    Audio: pos = 0, 1, 2 ...; EEG: the real time of every frame (chunk offset included, see TRACE.encode_eeg).
    ARGS:
       pos: [torch.Tensor], positions in 50 fps frames, shape (T,)
       d: [int], code dimension
       device: [torch.device], device of the output
       dtype: [torch.dtype], dtype of the output
    Returns
       [torch.Tensor], position code, shape (T, d)
    """
    pos = pos.to(device=device, dtype=torch.float32)[:, None]
    T = pos.size(0)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)[:, : d // 2]
    return pe.to(dtype)


class CrossAttnFusion(nn.Module):
    def __init__(self, C, d_eeg, heads=4, n_streams=1, lagband=False, lag_past=0.25, lag_future=0.75, ratio=1):
        """
        Build one cross-attention module per stream (query = audio latent, key / value = EEG), position projections and, optionally, a lag band.
        ARGS:
           C: [int], audio latent channels
           d_eeg: [int], EEG feature dimension
           heads: [int], number of attention heads
           n_streams: [int], number of audio streams S
           lagband: [bool], restrict attention to EEG frames within [-lag_past, +lag_future] s of each audio frame
           lag_past: [float], seconds of EEG before the audio frame that may be attended
           lag_future: [float], seconds of EEG after the audio frame that may be attended
           ratio: [int], audio frames per EEG frame (audio at ratio x 50 fps, e.g. 16 = 800 / 50); audio frame m sits at t = 0.02 m / ratio s, the output stays at the audio rate
        Returns
           None
        """
        super().__init__()
        self.n_streams, self.ratio = n_streams, int(ratio)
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
        """
        Fuse the EEG into the audio latents: z_fused = z_aud + CrossAttn(z_aud, z_eeg), one attention per stream.
        ARGS:
           z_aud: [torch.Tensor], audio latents, shape (B, S, T, C)
           z_eeg: [torch.Tensor], EEG features, shape (B, Te, d_eeg)
           return_attn: [bool], also return the head-averaged attention weights
           t_eeg: [torch.Tensor or None], start time in seconds of each EEG frame, shape (Te,); None = 0.02 * index
        Returns
           [torch.Tensor] z_fused of shape (B, S, T, C); with return_attn a tuple (z_fused, attention weights of shape (B, S, T, Te), T = audio frames at the audio rate, rows = audio frames, each row sums to 1)
        """
        B, _, T, C = z_aud.shape
        Te = z_eeg.size(1)
        pos_e = torch.arange(Te) if t_eeg is None else t_eeg * 50.0
        mask = None
        if self.lagband:                                          # additive float mask (T, Te): -inf outside the band, in seconds from the real frame times
            t_e = (torch.arange(Te) * 0.02 if t_eeg is None else t_eeg).to(z_aud.device, torch.float32)
            d = t_e[None, :] - torch.arange(T, device=z_aud.device, dtype=torch.float32)[:, None] * (0.02 / self.ratio)          # EEG time - audio time
            allowed = (d >= -self.lag_past - 1e-6) & (d <= self.lag_future + 1e-6)
            allowed |= ~allowed.any(1, keepdim=True)              # a row with no EEG frame in its band (clip edge) keeps full attention instead of NaN
            mask = torch.zeros(T, Te, device=z_aud.device, dtype=z_aud.dtype).masked_fill(~allowed, float("-inf"))
        pq = self.pos_q(sincos_pos(torch.arange(T) / self.ratio, C, z_aud.device, z_aud.dtype))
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
    """
    Linear interpolation of EEG-rate features onto the audio frame grid t = 0.02 m s, m = 0..T-1. Times outside the source range take the nearest frame
    (the 3 frames the EEG tower's unpadded patches leave at the end of a window are repeated).
    ARGS:
       z: [torch.Tensor], features at the source frames, shape (B, Te, D)
       t_src: [torch.Tensor], time in seconds of each source frame, increasing, shape (Te,)
       T: [int], number of audio frames
    Returns
       [torch.Tensor], features on the audio grid, shape (B, T, D)
    """
    t_src = t_src.to(z.device, torch.float32).contiguous()
    t_dst = torch.arange(T, device=z.device, dtype=torch.float32) * 0.02
    i = torch.searchsorted(t_src, t_dst).clamp(1, t_src.numel() - 1)
    t0, t1 = t_src[i - 1], t_src[i]
    w = ((t_dst - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0, 1)[None, :, None].to(z.dtype)
    return z[:, i - 1] * (1 - w) + z[:, i] * w


class LinearFusion(nn.Module):
    """Linear fusion, one Conv1d per stream. The EEG (B, Te, d_eeg = C) is repeated onto the audio frame grid (zero-order hold), then per stream s
        z_cat_s = [z_aud[:, s], z_eeg]  (2 channels, T frames, C features)  ->  Conv1d(2 -> 1, kernel k) over time, shared over the C features  ->  (B, 1, T, C)
    and the streams are concatenated on the channel axis -> z_fused (B, S, T, C). The conv starts as 'audio weight 1, EEG weight 0', so the separator starts audio-only
    and the EEG is learned in. Same interface as the other fusions (no attention weights: return_attn returns None for them)."""

    def __init__(self, C, d_eeg, n_streams=1, kernel=1, ratio=1):
        """
        Build one Conv1d(2 -> 1, kernel) per stream, initialised as 'audio weight 1, EEG weight 0'.
        ARGS:
           C: [int], audio latent channels (must equal d_eeg)
           d_eeg: [int], EEG feature dimension
           n_streams: [int], number of audio streams S
           kernel: [int], temporal kernel size of the convolution
           ratio: [int], audio frames per EEG frame (16 = 800 / 50): each EEG frame is repeated `ratio` times (zero-order hold; the last frame is held / the excess cropped to fit T)
        Returns
           None
        """
        super().__init__()
        self.ratio = int(ratio)
        assert C == d_eeg, f"linear fusion stacks z_aud and z_eeg as 2 channels: C ({C}) must equal d_eeg ({d_eeg})"
        self.conv = nn.ModuleList(nn.Conv1d(2, 1, kernel, padding=kernel // 2) for _ in range(n_streams))
        for c in self.conv:
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)
            c.weight.data[0, 0, kernel // 2] = 1.0

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """
        Repeat the EEG onto the audio frame grid and mix it with each audio stream by a Conv1d over time (shared over the C features).
        ARGS:
           z_aud: [torch.Tensor], audio latents, shape (B, S, T, C)
           z_eeg: [torch.Tensor], EEG features, shape (B, Te, C)
           return_attn: [bool], interface compatibility; True returns (z_fused, None)
           t_eeg: [torch.Tensor or None], unused (interface of the fusions)
        Returns
           [torch.Tensor] z_fused of shape (B, S, T, C); with return_attn the tuple (z_fused, None)
        """
        B, S, T, C = z_aud.shape
        e = z_eeg.repeat_interleave(self.ratio, dim=1)[:, :T]                    # (B, <= T, C): frame k of the EEG covers audio frames [k r, (k + 1) r), the excess cropped
        if e.size(1) < T:                                                        # the tower's unpadded patches leave the last frames short: hold the last EEG frame
            e = torch.cat([e, e[:, -1:].expand(-1, T - e.size(1), -1)], 1)
        outs = []
        for s, conv in enumerate(self.conv):
            x = torch.stack([z_aud[:, s], e], 1)                                 # (B, 2, T, C) = z_cat_s
            y = conv(x.permute(0, 3, 1, 2).reshape(B * C, 2, T))                 # (B C, 1, T)
            outs.append(y.view(B, C, 1, T).permute(0, 2, 3, 1))                  # (B, 1, T, C)
        z = torch.cat(outs, 1)
        return (z, None) if return_attn else z


class FiLMFusion(nn.Module):
    """FiLM fusion: the EEG is the CONDITION, the mixture's audio latent is the INPUT that gets modulated:
        z_fused = z_aud * (1 + gamma(EEG)) + beta(EEG),    (gamma, beta) per stream, channel and frame.
    The EEG (B, Te, d_eeg) is LayerNorm + Linear to C, repeated onto the audio frame grid (each EEG frame covers `ratio` audio frames), passed through a depthwise lag conv (k = 31 frames = +-300 ms at 50 fps, the
    cortical response follows the audio by a few hundred ms) with a residual, and a 1x1 conv gives gamma and beta for all streams. That conv is zero-initialised,
    so the separator starts audio-only and the EEG is learned in. Same interface as CrossAttnFusion (no attention weights: return_attn returns None for them)."""

    def __init__(self, C, d_eeg, n_streams=1, lag_kernel=None, ratio=1):
        """
        ARGS:
           C: [int], audio latent channels
           d_eeg: [int], EEG feature dimension
           n_streams: [int], number of audio streams S
           lag_kernel: [int], kernel size in AUDIO frames of the depthwise lag conv; None = the 31-frame / +-300 ms window of 50 fps scaled to the audio rate (30 ratio + 1 frames)
           ratio: [int], audio frames per EEG frame (16 = 800 / 50): each EEG frame is repeated `ratio` times (zero-order hold, as in LinearFusion; the last frame is held / the excess cropped to fit T)
        Returns
           None
        """
        super().__init__()
        self.n_streams, self.C = n_streams, C
        self.ratio = int(ratio)
        if lag_kernel is None:
            lag_kernel = 30 * self.ratio + 1
        assert lag_kernel % 2 == 1, f"lag_kernel must be odd to keep the length, got {lag_kernel}"
        self.norm = nn.LayerNorm(d_eeg)
        self.proj = nn.Linear(d_eeg, C)
        self.lag = nn.Conv1d(C, C, lag_kernel, padding=lag_kernel // 2, groups=C)
        self.mix = nn.Conv1d(C, C, 1)
        self.act = nn.GELU()
        self.film = nn.Conv1d(C, n_streams * 2 * C, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """
        Modulate the audio latent by the EEG: z_fused = z_aud * (1 + gamma(EEG)) + beta(EEG).
        ARGS:
           z_aud: [torch.Tensor], audio latents, shape (B, S, T, C)
           z_eeg: [torch.Tensor], EEG features, shape (B, Te, d_eeg)
           return_attn: [bool], interface compatibility; True returns (z_fused, None)
           t_eeg: [torch.Tensor or None], unused (interface of the fusions)
        Returns
           [torch.Tensor] z_fused of shape (B, S, T, C); with return_attn the tuple (z_fused, None)
        """
        B, S, T, C = z_aud.shape
        h = self.proj(self.norm(z_eeg))                                        # (B, Te, C)
        h = h.repeat_interleave(self.ratio, dim=1)[:, :T]                      # (B, <= T, C): frame k of the EEG covers audio frames [k r, (k + 1) r), the excess cropped
        if h.size(1) < T:                                                      # the tower's unpadded patches leave the last frames short: hold the last EEG frame
            h = torch.cat([h, h[:, -1:].expand(-1, T - h.size(1), -1)], 1)
        h = h.transpose(1, 2)                                                  # (B, C, T)
        h = h + self.mix(self.act(self.lag(h)))
        gb = self.film(h).view(B, S, 2, C, T)
        gamma, beta = gb[:, :, 0].transpose(2, 3), gb[:, :, 1].transpose(2, 3) # (B, S, T, C)
        z = z_aud * (1 + gamma) + beta
        return (z, None) if return_attn else z



class TemporalFiLMFusion(nn.Module):
    """Windowed temporal FiLM fusion for the fast-rate waveform path. The mixture latent stays at the fast rate; only the conditioning goes through a 50 fps branch:
        z_mix (B, 1, Tf, C) fast rate --RateCompressor--> a (B, T, d_h)                                              T = Tf / ratio, frame j at 0.02 j s
        z_eeg (B, Te, d_eeg) 50 fps  --LayerNorm + Linear, aligned to the T grid by the real frame times, dropout--> e (B, T, d_h)
        e_win[i] = sum_k w_k * e[i + k], k = 0..K-1 (depthwise Conv1d, one K-tap filter per channel; the EEG lags the audio, so the frames AFTER audio frame i are the informative ones;
                   init: uniform 1/K, or 'lag' = mean of 6 frames starting 5 frames ahead)
        x = [a, e_win]                                                                                               (B, T, 2 d_h)  --Linear + GELU--> bi-GRU (integrates the evidence over the whole clip) --head (zero-init last layer)--> gamma = tanh(.), beta   (B, T, C)
        gamma, beta --expanded to the fast rate ('interp' linear | 'repeat' nearest)--> z_fused = z_mix * (1 + gamma) + beta   (B, 1, Tf, C)
    Same interface as the other fusions: z_aud (B, S, Tf, C) in, z_fused (B, S, Tf, C) out (S = 1), so it replaces LinearFusion. The head is zero-initialised, so the
    separator starts as the plain fast-rate one (z_fused = z_mix) and the EEG is learned in."""

    def __init__(self, C, d_eeg, n_streams=1, ratio=32, d_h=64, gru_hidden=64, eeg_dropout=0.2, bottleneck=0, expand="interp", K=16, init="uniform"):
        """
        ARGS:
           C: [int], channels of z_mix (the encoder channels Nx) = channels of gamma / beta
           d_eeg: [int], EEG feature dimension
           n_streams: [int], must be 1 (waveform encoder)
           ratio: [int], fast frames per 50 fps frame (1600 / 50 = 32)
           d_h: [int], width of the compressed mixture / EEG projections and of the GRU input
           gru_hidden: [int], GRU hidden size per direction (the bottleneck of the conditioning: the 2 * gru_hidden state is all the head sees)
           eeg_dropout: [float], dropout on the projected EEG in front of the window conv
           bottleneck: [int], 0 = the head is one Linear(2 gru_hidden -> 2 C); > 0 = Linear -> GELU -> Linear through this width
           expand: [str], 'interp' = gamma / beta linearly interpolated to the fast rate | 'repeat' = nearest 50 fps frame (staircase)
           K: [int], taps of the EEG window conv in 50 fps frames: audio frame i sees EEG frames i .. i + K - 1 (K = 16: 0 - 300 ms)
           init: [str], init of the window conv: 'uniform' = 1/K on every tap | 'lag' = mean of 6 taps from tap 5 (100 - 220 ms), zero elsewhere
        """
        super().__init__()
        assert n_streams == 1, f"TemporalFiLMFusion supports one stream (waveform encoder), got {n_streams}"
        assert expand in ("interp", "repeat"), f"expand must be 'interp' or 'repeat', got {expand!r}"
        assert init in ("uniform", "lag"), f"init must be 'uniform' or 'lag', got {init!r}"
        lag_start, lag_win = (0, K) if init == "uniform" else (5, 6)
        assert lag_start + lag_win <= K, f"init 'lag' needs K >= {lag_start + lag_win}, got K = {K}"
        self.C, self.ratio, self.expand, self.K = int(C), int(ratio), expand, int(K)
        self.compress = RateCompressor(C, d_h, ratio)                  # (B, C, Tf) -> (B, 1, T, d_h), LayerNorm at its output
        self.eeg_norm, self.eeg_proj = nn.LayerNorm(d_eeg), nn.Linear(d_eeg, d_h)
        self.eeg_drop = nn.Dropout(eeg_dropout)
        self.win = nn.Conv1d(d_h, d_h, self.K, groups=d_h, bias=False)  # depthwise: one K-tap filter per channel; out[i] = sum_k w_k e[i + k] (right pad K - 1, no left pad)
        nn.init.zeros_(self.win.weight)
        self.win.weight.data[:, :, lag_start:lag_start + lag_win] = 1.0 / lag_win
        self.inp = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.GELU())
        self.gru = nn.GRU(d_h, gru_hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * gru_hidden, 2 * C) if bottleneck <= 0 else nn.Sequential(nn.Linear(2 * gru_hidden, bottleneck), nn.GELU(), nn.Linear(bottleneck, 2 * C))
        last = self.head if bottleneck <= 0 else self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.last_film = None                                          # (gamma, beta) at 50 fps of the last forward, detached, for diagnostics

    def window_profile(self):
        """
        The learned lag profile: |w_k| averaged over the channels, to read after training (a hump that decays before the last tap = K is long enough).
        Returns
           [torch.Tensor], shape (K,), tap k = lag 20 k ms
        """
        return self.win.weight.detach().abs().mean((0, 1))

    def _to_fast(self, x, Tf):
        """
        ARGS:
           x: [torch.Tensor], 50 fps sequence, shape (B, T, C); frame j is centred on fast frame j * ratio (the compressor's strided convs are centred)
           Tf: [int], number of fast frames
        Returns
           [torch.Tensor], shape (B, Tf, C)
        """
        pos = torch.arange(Tf, device=x.device, dtype=torch.float32) / self.ratio          # position in 50 fps frames
        T = x.size(1)
        if self.expand == "repeat":
            return x[:, pos.round().long().clamp(0, T - 1)]
        i0 = pos.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(max=T - 1)
        w = (pos - i0.to(pos.dtype)).clamp(0, 1)[None, :, None].to(x.dtype)
        return x[:, i0] * (1 - w) + x[:, i1] * w

    def forward(self, z_aud, z_eeg, return_attn=False, t_eeg=None):
        """
        ARGS:
           z_aud: [torch.Tensor], mixture latent at the fast rate, shape (B, 1, Tf, C)
           z_eeg: [torch.Tensor], EEG features at 50 fps, shape (B, Te, d_eeg)
           return_attn: [bool], interface compatibility; True returns (z_fused, None)
           t_eeg: [torch.Tensor or None], start time in seconds of each EEG frame, shape (Te,); None = 0.02 * index
        Returns
           [torch.Tensor] z_fused of shape (B, 1, Tf, C); with return_attn the tuple (z_fused, None)
        """
        B, S, Tf, C = z_aud.shape
        K = self.K
        z = z_aud[:, 0]                                                                    # (B, Tf, C)
        a = self.compress(z.transpose(1, 2))[:, 0]                                         # (B, T, d_h)
        T = a.size(1)
        te = torch.arange(z_eeg.size(1)) * 0.02 if t_eeg is None else t_eeg
        e = interp_to_audio_grid(self.eeg_proj(self.eeg_norm(z_eeg)), te, T)               # (B, T, d_h) on the compressed grid (frame j at 0.02 j s), by the real frame times
        e = self.eeg_drop(e)
        e_win = self.win(F.pad(e.transpose(1, 2), (0, K - 1))).transpose(1, 2)             # (B, T, d_h): e_win[i] = sum_k w_k e[i + k], zeros past the clip end
        h, _ = self.gru(self.inp(torch.cat([a, e_win], -1)))                                    # (B, T, 2 gru_hidden)
        gamma, beta = self.head(h).float().chunk(2, -1)                                    # (B, T, C) each
        gamma = torch.tanh(gamma)                                                          # 1 + gamma in (0, 2); 0 at init
        self.last_film = (gamma.detach(), beta.detach())
        gamma, beta = self._to_fast(gamma, Tf).to(z.dtype), self._to_fast(beta, Tf).to(z.dtype)
        out = (z * (1 + gamma) + beta).unsqueeze(1)                                        # (B, 1, Tf, C)
        return (out, None) if return_attn else out
