"""
EEG-conditioned target speaker extraction (TSE) on top of the frozen contrastive EEG tower (the TRACE model).

  mixture (B, N) @ audio_sr
    -> power compression  y = sign(x) |x / std|^p                      (std of the mixture, p = model.power)
    -> WaveEncoder        Conv1d(1, Nx, L, stride L / 2) + ReLU          z_enc (B, Nx, Tf)   fast rate: audio_sr / (L / 2) frames / s (800 for 8 kHz, L = 20)

  EEG (B, T, 64) -> frozen EEGTower (patch 8 / stride 3, 50 fps) -> EEGProjMLP (trainable residual MLP on z_eeg, zero-init) -> z_eeg (B, 248, 256) for a 5 s clip

  fusion (model.fusion), on the fast-rate latent z_enc, the EEG at 50 fps:
    'temporal_film'  TemporalFiLMFusion: windowed GRU-FiLM, z_fused = z_enc (1 + gamma) + beta
    'film'           FiLMFusion:         per-frame FiLM from the EEG repeated to the fast rate
    'linear'         LinearFusion:       Conv1d(2 -> 1) on [z_enc, EEG repeated to the fast rate]
    'cross_attn'     CrossAttnFusion:    audio queries, EEG keys / values
  separator: NeuroHeed's DPRNN (model/trace/dprnn.py) on z_fused -> ReLU mask (B, Nx, Tf);  z_masked = z_enc * mask
  pair gate (train.loss sisdr+pair_ce / sisdr+pair_adv): g (B,) from the pair head on (mixture, open output, EEG) moves the latent from z_enc (g = 0, the mixture) to z_masked (g = 1):
    mask_setup 'linear'     z_enc + g (z_masked - z_enc)
    mask_setup 'geometric'  z_enc * mask^g  (log-domain interpolation, see gate_mask)
  decoder: WaveDecoder, Linear(Nx -> L) per frame + overlap-add  -> the POWER-COMPRESSED estimate (B, N) -> decompress -> waveform

Default designs: runs/tse_STFT_waveform_(4-1mix)_tempFiLMfus (no gate, train.loss sisdr) and runs/tse_STFT_waveform_(4-1mix)_tempFiLMfus_adv (gate, train.loss sisdr+pair_adv); the fusion is the free choice.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.trace.fusion import CrossAttnFusion, LinearFusion, FiLMFusion, TemporalFiLMFusion, interp_to_audio_grid
from model.trace.dprnn import DPRNN
from model.trace.audio_modules import WaveEncoder, WaveDecoder, compress_wave, decompress_wave


class PairHeadSeq(nn.Module):
    """Paired / unpaired classifier on the GLOBAL EEG-audio coupling (the only pair head), both in the frozen contrastive embedding space.
    c_mix = mean_t cos(w2v(mixture)(t), z_eeg(t)) and c_y = mean_t cos(w2v(y)(t), z_eeg(t)), y the separator's output (detached). Per-frame cosines of the time-centred embeddings
    (the EEG is interpolated onto the audio's 50 fps grid), then AVERAGED over frames: the alignment is treated as a global property of the window, not a frame-level one.
    Features (B, 3) = [c_mix, c_y, c_y - c_mix], NOT rescaled (the first layer finds the scale). Classifier: logit = Linear(Dropout(GELU(Linear(3 -> hidden)))).
    z_eeg is not detached (the BCE trains the head and the EEG MLP); the audio tower is frozen."""

    def __init__(self, audio_tower, hidden=32, dropout=0.0, fused_dim=None, n_streams=1, fused_hidden=32, fused_detach=False):
        """
        Build the pair classifier: Linear(3 -> hidden), GELU, Dropout, Linear(hidden -> 1), plus an optional z_fused branch.
        ARGS:
           audio_tower: [nn.Module], frozen contrastive audio tower (wav2vec2 + projection head)
           hidden: [int], width of the hidden layer
           dropout: [float], dropout on the hidden vector (training only)
           fused_dim: [int or None], channels C of z_fused; None = no z_fused branch
           n_streams: [int], number of streams of z_fused
           fused_hidden: [int], width of the per-stream projection of z_fused
           fused_detach: [bool], True = the loss does not reach the separator through z_fused
        Returns
           None
        """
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
        """
        Set the training mode of the module; the frozen audio tower always stays in eval mode.
        ARGS:
           mode: [bool], True = training mode
        Returns
           [nn.Module], self
        """
        super().train(mode)
        self.tower.eval()
        return self

    @staticmethod
    def _cos_seq(a, e):
        """
        Frame-wise cosine similarity of the time-centred embeddings, averaged over the frames.
        ARGS:
           a: [torch.Tensor], audio embeddings, shape (B, Ta, d)
           e: [torch.Tensor], EEG embeddings on the audio frame grid, shape (B, Ta, d)
        Returns
           [torch.Tensor], time-averaged cosine, shape (B,)
        """
        a, e = F.normalize(a - a.mean(1, keepdim=True), dim=-1), F.normalize(e - e.mean(1, keepdim=True), dim=-1)
        return (a * e).sum(-1).mean(1)

    def features(self, wav_mix, wav_y, z_eeg, t_eeg, mix_rep=1):
        """
        Global EEG-audio coupling features: c_mix = mean_t cos(w2v(mixture), z_eeg), c_y = mean_t cos(w2v(y), z_eeg), unscaled.
        ARGS:
           wav_mix: [torch.Tensor], mixture waveforms, shape (B, N)
           wav_y: [torch.Tensor], the separator's open output waveforms, shape (B, N)
           z_eeg: [torch.Tensor], EEG features (not detached), shape (B, Te, d)
           t_eeg: [torch.Tensor], start time in seconds of each EEG frame, shape (Te,)
           mix_rep: [int], number of repeated copies of the same mixtures in the batch
        Returns
           [torch.Tensor], [c_mix, c_y, c_y - c_mix], shape (B, 3)
        """
        B = wav_mix.size(0)
        with torch.no_grad():
            a_mix = self.tower(wav_mix[:B // mix_rep].detach().float()).float().repeat(mix_rep, 1, 1)       # (B, Ta, d) 50 fps
            a_y = self.tower(wav_y.detach().float()).float()                                               # (B, Ta, d)
        T = min(a_mix.size(1), a_y.size(1))
        e = interp_to_audio_grid(z_eeg.float(), t_eeg, T)                                                  # (B, T, d): NOT detached, the BCE reaches the trainable EEG MLP in front of the frozen tower
        c_mix, c_y = self._cos_seq(a_mix[:, :T], e), self._cos_seq(a_y[:, :T], e)
        return torch.stack([c_mix, c_y, c_y - c_mix], 1)       # (B, 3)

    def fused_term(self, z_fused):
        """
        Learned term from the fused latents. 
        ARGS:
           z_fused: [torch.Tensor], fused latents, shape (B, S, Tz, C)
        Returns
           [torch.Tensor], hidden pre-activation term, shape (B, hidden)
        """
        z = z_fused.detach() if self.fused_detach else z_fused
        h = torch.cat([self.seq_fz_proj[s](self.fz_norm[s](z[:, s].float())).mean(1) for s in range(self.n_streams)], -1)
        return self.seq_fz_out(h)

    def forward(self, wav_mix, wav_y, z_eeg, t_eeg, mix_rep=1, z_fused=None):
        """
        Paired / unpaired logit of the EEG-mixture coupling (> 0 = the EEG goes with this mixture).
        ARGS:
           wav_mix: [torch.Tensor], mixture waveforms, shape (B, N)
           wav_y: [torch.Tensor], the separator's open output waveforms, shape (B, N)
           z_eeg: [torch.Tensor], EEG features, shape (B, Te, d)
           t_eeg: [torch.Tensor], start time in seconds of each EEG frame, shape (Te,)
           mix_rep: [int], number of repeated copies of the same mixtures in the batch
           z_fused: [torch.Tensor or None], fused latents, shape (B, S, Tz, C); used only if the head was built with fused_dim
        Returns
           [torch.Tensor], logit, shape (B,)
        """
        f = self.features(wav_mix, wav_y, z_eeg, t_eeg, mix_rep)
        h = self.seq_fc1(f)                                                      # (B, 3) -> (B, hidden)
        if self.fused_dim is not None and z_fused is not None:
            h = h + self.fused_term(z_fused)
        return self.seq_out(self.drop(F.gelu(h))).squeeze(-1)                    # -> dropout -> Linear -> (B,)


def gate_mask(z_enc, z_mask, g, eps):
    """
    Geometric (power) gate of the mask: z_out = z_enc * mask^g. g = 0 gives z_enc (the mixture), g = 1 the masked latent; in between the mask is interpolated in the log domain (its dB value is
    scaled by g), so a deeply suppressing mask stays deep (the linear blend z_enc + g (z_masked - z_enc) leaves a floor of 1 - g). exp(g log(m + eps)) - g eps is exactly 1 at g = 0 and exactly m at g = 1.
    Only the mask goes through log / exp, never z_enc. fp32.
    ARGS:
       z_enc: [torch.Tensor], encoder latent, shape (B, Nx, Tf)
       z_mask: [torch.Tensor], ReLU mask (>= 0), shape (B, Nx, Tf)
       g: [torch.Tensor], gate, shape (B, 1, 1)
       eps: [float], smooth floor of the log (> 0: the mask can be exactly 0)
    Returns
       [torch.Tensor], gated latent, shape (B, Nx, Tf)
    """
    g = g.float()
    return z_enc * (torch.exp(g * torch.log(z_mask + eps)) - g * eps)



class EEGProjMLP(nn.Module):
    """Trainable 2-layer residual MLP on the frozen EEG tower's output z_eeg (per frame): x + Linear(GELU(Linear(x))). The last layer is zero-initialised, so it starts as the identity
    (the fusion sees the tower's features) and learns to reshape them, e.g. to make noise / zero inputs distinguishable from real EEG."""
    def __init__(self, ch=64, hidden=128):
        """
        Build the 2-layer MLP; the last layer is zero-initialised so the module starts as the identity.
        ARGS:
           ch: [int], feature width (d_eeg)
           hidden: [int], hidden width
        Returns
           None
        """
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(ch, hidden), nn.Linear(hidden, ch)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        """
        Residual MLP applied per time step: x + Linear(GELU(Linear(x))).
        ARGS:
           x: [torch.Tensor], EEG features, shape (B, Te, ch)
        Returns
           [torch.Tensor], reshaped EEG features, shape (B, Te, ch)
        """
        return x + self.fc2(F.gelu(self.fc1(x)))



class TRACE(nn.Module):
    """EEG-conditioned target speaker extraction with the NeuroSpex waveform encoder / decoder (see the module docstring for the pipeline). With the pair gate on (pair_gate), a first decoder pass on the open
    mask feeds the pair head, whose gate moves the latent from z_enc (g = 0) to the masked latent (g = 1) before the final decoder pass; the open pass costs one extra no-grad decoder pass.
    fusion: 'temporal_film' | 'film' | 'linear' | 'cross_attn'.
    """

    def __init__(self, eeg_tower, d_eeg=256, N=64, H=128, K=100, n_blocks=6, power=0.3, attn_heads=4, eeg_chunk_s=5.0, fusion="temporal_film", fuse_kernel=1,
                 enable_lagband=False, lag_past=0.25, lag_future=0.75, pair_gate=False, hard_gate_eval=False, pair_audio_tower=None, pair_dropout=0.0, pair_zfused="off",
                 pair_gate_detach=False, eeg_mlp_hidden=128, mask_setup="geometric", mask_eps=1e-3, wave_Nx=256, wave_L=20, wave_ratio=32, fuse_kwargs=None):
        """
        Build the EEG-conditioned target speaker extractor (see the class docstring for the pipeline).
        ARGS:
           eeg_tower: [nn.Module], EEG tower of the contrastive checkpoint (frozen)
           d_eeg: [int], EEG feature dimension
           N: [int], DPRNN bottleneck channels
           H: [int], DPRNN LSTM hidden size per direction
           K: [int], DPRNN chunk length in frames (at the encoder's fast rate)
           n_blocks: [int], number of DPRNN blocks
           power: [float], power-law compression exponent of the waveform
           attn_heads: [int], heads of the cross-attention fusion
           eeg_chunk_s: [float], window length in seconds the EEG tower was trained on; longer inputs are chunked
           fusion: [str], 'temporal_film' | 'film' | 'linear' | 'cross_attn'
           fuse_kernel: [int], temporal kernel of the linear fusion
           enable_lagband: [bool], cross_attn: restrict the attention to a lag band around each audio frame
           lag_past: [float], cross_attn lag band: seconds of EEG before the audio frame
           lag_future: [float], cross_attn lag band: seconds of EEG after the audio frame
           pair_gate: [bool], build the pair head whose gate is applied to the mask
           hard_gate_eval: [bool], binarise the gate in eval mode
           pair_audio_tower: [nn.Module or None], frozen audio tower of the pair head, required with pair_gate
           pair_dropout: [float], dropout of the pair head
           pair_zfused: [str], 'off' | 'detach' | 'grad': z_fused as an input of the pair head
           pair_gate_detach: [bool], the gate carries no gradient
           eeg_mlp_hidden: [int], hidden width of the trainable residual MLP (EEGProjMLP) on the tower's output
           mask_setup: [str], how the gate g acts on the mask: 'linear' = z_enc + g (z_masked - z_enc) | 'geometric' = z_enc * mask^g (see gate_mask)
           mask_eps: [float], geometric: smooth floor of the log of the mask (> 0: the ReLU mask can be exactly 0)
           wave_Nx: [int], channels of the waveform encoder (= the DPRNN width = the fusion width)
           wave_L: [int], encoder kernel / decoder frame length in samples (stride and hop L / 2)
           wave_ratio: [int], encoder frame rate / 50 (audio_sr / (L / 2) / 50: 16 for 8 kHz, L = 20), the factor between the fast rate and the EEG's 50 fps
           fuse_kwargs: [dict or None], extra keyword arguments of TemporalFiLMFusion (d_h, gru_hidden, eeg_dropout, bottleneck, expand, K, init)
        Returns
           None
        """
        super().__init__()
        assert fusion in ("cross_attn", "film", "linear", "temporal_film"), f"fusion must be 'cross_attn', 'film', 'linear' or 'temporal_film', got {fusion!r}"
        assert mask_setup in ("linear", "geometric"), f"mask_setup must be 'linear' or 'geometric', got {mask_setup!r}"
        assert not (pair_gate and mask_setup == "geometric") or mask_eps > 0, "the ReLU mask can be exactly 0: mask_setup 'geometric' needs model.mask_eps > 0"
        assert fusion in ("cross_attn", "film", "temporal_film") or wave_Nx == d_eeg, f"the linear fusion stacks z_enc and the EEG as 2 channels, wave_Nx ({wave_Nx}) must equal d_eeg ({d_eeg})"
        assert pair_zfused in ("off", "detach", "grad"), f"pair_zfused must be 'off', 'detach' or 'grad', got {pair_zfused!r}"
        assert not pair_gate or pair_audio_tower is not None, "pair_gate needs the frozen contrastive audio tower (pair_audio_tower, see load_audio_tower)"
        self.fusion, self.mask_setup, self.mask_eps = fusion, mask_setup, float(mask_eps)
        self.pair_gate = bool(pair_gate)                          # off by default: no extra parameters
        self.pair_gate_detach = bool(pair_gate_detach)            # True: the gate g carries no gradient (SI-SDR / adv do not train the head, only the BCE does); False: every loss term reaches the head through g
        self.hard_gate_eval = bool(hard_gate_eval)                # in eval mode the gate is binarised: g = 1 if p >= gate_threshold else 0 (training always uses the soft p)
        self.force_gate = None                                    # diagnostic (eval_tse): 1.0 / 0.0 forces the gate open / closed; None = the classifier decides
        self.g_min = 0.0                                          # affine floor of the gate: g = g_min + (1 - g_min) sigmoid(logit) (set from model.g_min; 0 = off)
        self.gate_threshold = 0.5                                 # hard gate: open iff p >= gate_threshold (settable, e.g. by eval_tse.py --gate_threshold)
        self.gate_tau = 1.0                                       # eval-only temperature of the soft gate: p = sigmoid(logit / gate_tau); > 1 flattens the gate towards 0.5, < 1 sharpens it towards 0 / 1 (training always uses 1)
        self.gate_lo = None                                       # eval-only clamped gate: g = clip((p - gate_lo) / (gate_hi - gate_lo), 0, 1); None = off (set both, e.g. by eval_tse.py --gate clamp)
        self.gate_hi = None
        self.eeg_chunk_s, self.power = float(eeg_chunk_s), power  # eeg_chunk_s: window length the EEG tower was trained on; longer inputs are cut into chunks of this
        self.wave_Nx, self.wave_L = int(wave_Nx), int(wave_L)
        self.last_est_comp = None                                 # the power-compressed estimate of the last forward (with its graph): what train.sisdr_domain 'compressed' scores

        self.eeg_tower = eeg_tower                                # frozen
        self.eeg_tower.requires_grad_(False)
        self.eeg_tower.eval()
        self.eeg_proj = EEGProjMLP(d_eeg, eeg_mlp_hidden)         # trainable residual MLP on the tower's output z_eeg (identity at init)

        self.enc = WaveEncoder(wave_Nx, wave_L)                    # power-compressed mixture (B, N) -> z_enc (B, Nx, Tf) fast rate
        self.dec = WaveDecoder(wave_Nx, wave_L)                   # masked latent (B, Nx, Tf) -> the power-compressed estimate (B, N)
        self.fuse = {"cross_attn": lambda: CrossAttnFusion(wave_Nx, d_eeg, attn_heads, 1, enable_lagband, lag_past, lag_future, wave_ratio),
                     "film": lambda: FiLMFusion(wave_Nx, d_eeg, 1, None, wave_ratio),
                     "linear": lambda: LinearFusion(wave_Nx, d_eeg, 1, fuse_kernel, wave_ratio),
                     "temporal_film": lambda: TemporalFiLMFusion(wave_Nx, d_eeg, 1, wave_ratio, **(fuse_kwargs or {}))}[fusion]()
        self.pair_zfused = pair_zfused if self.pair_gate else "off"   # z_fused as an input of the pair head: 'detach' = BCE trains only the head (and eeg_proj through z_eeg), 'grad' = BCE also reaches fuse / enc
        self.pair_head = PairHeadSeq(pair_audio_tower, dropout=pair_dropout, fused_dim=wave_Nx if self.pair_zfused != "off" else None, n_streams=1, fused_detach=self.pair_zfused == "detach") if self.pair_gate else None
        self.dprnn = DPRNN(wave_Nx, N, H, K, n_blocks)   # z_fused (B, Nx, Tf) -> ReLU mask (B, Nx, Tf)

    def train(self, mode=True):
        """
        Set the training mode of the module; the frozen EEG tower always stays in eval mode.
        ARGS:
           mode: [bool], True = training mode
        Returns
           [nn.Module], self
        """
        super().train(mode)
        self.eeg_tower.eval()                                     # keep dropout / norm of the frozen tower off
        return self

    def clamp_gate(self, p):
        """Eval-only saturating gate: 0 for p <= gate_lo, 1 for p >= gate_hi, linear in between (so an accepted window is fully open, no mixture leaks in)."""
        return ((p - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0)

    def gate(self, logit):
        """
        Turn the pair-head logit into the gate g in [0, 1] that moves the latent from z_enc (g = 0) to the masked latent (g = 1). force_gate (diagnostic) overrides it; in eval mode with hard_gate_eval
        g = 1 if p >= gate_threshold else 0; otherwise g = g_min + (1 - g_min) p with p = sigmoid(logit / gate_tau) (gate_tau = 1 in training). With pair_gate_detach, g carries no gradient.
        ARGS:
           logit: [torch.Tensor], pair-head logit, shape (B,)
        Returns
           [torch.Tensor], gate, shape (B,)
        """
        if self.force_gate is not None:
            return torch.full_like(logit, float(self.force_gate))

        p = torch.sigmoid(logit.float() / (1.0 if self.training else self.gate_tau))

        if self.hard_gate_eval and not self.training:
            g = (p >= self.gate_threshold).float()
        elif self.gate_lo is not None and not self.training:
            g = self.clamp_gate(p)
        else:
            g = self.g_min + (1.0 - self.g_min) * p
        return g.detach() if self.pair_gate_detach else g

    FROZEN_PREFIXES = ("pair_head.tower.w2v.",)                   # the pair head's frozen wav2vec2 weights (hundreds of MB): not saved, rebuilt from the HF id

    def light_state_dict(self):
        """
        state_dict without the frozen wav2vec2 backbone of the pair head, so epoch checkpoints stay small.
        ARGS:
           None
        Returns
           [dict], parameter name -> tensor
        """
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.FROZEN_PREFIXES)}

    def load_light_state_dict(self, sd):
        """
        Load a light_state_dict() checkpoint (non-strict); only the frozen wav2vec2 keys may be missing.
        ARGS:
           sd: [dict], parameter name -> tensor, as returned by light_state_dict()
        Returns
           [NamedTuple], result of load_state_dict (missing_keys, unexpected_keys)
        """
        sd = {("enc." + k[len("enc.encoder."):] if k.startswith("enc.encoder.") else k): v for k, v in sd.items()}      # checkpoints saved before the WaveFrontEnd wrapper was removed: enc.encoder.conv1d.weight -> enc.conv1d.weight
        res = self.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if not k.startswith(self.FROZEN_PREFIXES)] + list(res.unexpected_keys)
        assert not bad, f"checkpoint does not match the model: {bad[:6]}"
        return res

    def encode_eeg(self, eeg, subject):
        """
        Encode the EEG with the frozen tower, then the trainable residual MLP. Input longer than eeg_chunk_s is cut into NON-OVERLAPPING chunks of eeg_chunk_s (the length the tower was trained on), each is encoded on
        its own and the features are concatenated along time (a 10 s input gives 2 x 248 = 496 frames). The returned frame times are chunk offset + 0.02 x frame, so the gaps the tower's unpadded patches
        leave at each chunk end do not accumulate into a drift against the audio frames.
        ARGS:
           eeg: [torch.Tensor], EEG, shape (B, T, 64)
           subject: [torch.Tensor], global subject ids, shape (B,)
        Returns
           [tuple of torch.Tensor], (z_eeg of shape (B, Te, d_eeg), t_eeg: start time in seconds of every frame, shape (Te,))
        """
        n = int(round(self.eeg_chunk_s * getattr(self.eeg_tower, "eeg_sr", 64)))
        parts, times = [], []
        with torch.no_grad():                                                      # frozen tower: no backward through it
            for c, x in enumerate(eeg.split(n, dim=1)):
                z = self.eeg_tower(x, subject)
                parts.append(z)
                times.append(c * self.eeg_chunk_s + torch.arange(z.size(1), device=z.device) * 0.02)
        z, times = torch.cat(parts, dim=1), torch.cat(times)
        return self.eeg_proj(z.float()), times                                     # per-frame residual MLP on the tower's features (identity at init)

    def compress_like(self, x, mix):
        """
        Power-compress waveforms with the scale of the mixture: sign(x) |x / std|^power, the domain of the model's output and of train.sisdr_domain 'compressed'.
        ARGS:
           x: [torch.Tensor], waveforms (mixture, sources), shape (B, N)
           mix: [torch.Tensor], the mixtures whose std sets the scale, shape (B, N)
        Returns
           [torch.Tensor], compressed waveforms, shape (B, N), fp32
        """
        return compress_wave(x.float(), mix.float().std(-1).clamp_min(1e-5)[:, None], self.power)

    def forward(self, mix, eeg, subject, return_spec=False, return_attn=False, return_pair=False, mix_rep=1):
        """
        Extract the target speaker from the mixture, conditioned on the EEG: power-compressed mixture -> encoder (fast rate) -> fusion with the EEG -> DPRNN mask on the encoder latent -> [pair gate] -> decoder
        -> the power-compressed estimate -> decompressed waveform. With the pair gate on, a first decoder pass on the open mask feeds the pair head, whose gate (see TRACE.gate) moves the latent from z_enc
        (g = 0) to the masked latent (g = 1) before the final decoder pass; the returned wav is the gated one. The compressed estimate (with its graph) is kept in self.last_est_comp for the
        compressed-domain SI-SDR.
        ARGS:
           mix: [torch.Tensor], mixture waveform, shape (B, N)
           eeg: [torch.Tensor], EEG, shape (B, T, 64)
           subject: [torch.Tensor], global subject ids, shape (B,)
           return_spec: [bool], interface of the trainer: the second output is None (there is no STFT estimate)
           return_attn: [bool], also return the cross-attention weights (None for the fusions without attention)
           return_pair: [bool], also return the pair logit
           mix_rep: [int], the batch holds mix_rep copies of the same mixtures, so the pair head embeds each mixture once (training passes 1)
        Returns
           [torch.Tensor] wav of shape (B, N); if any return_* flag is set, a tuple (wav, [None], [attention weights of shape (B, 1, Tf, Te)], [pair logit of shape (B,), None without pair_gate]) in that order, keeping only the requested items
        """
        num_samples = mix.size(-1)
        with torch.autocast(mix.device.type, enabled=False):
            mixture_std = mix.float().std(-1).clamp_min(1e-5)[:, None]                                              # (B, 1)
            mixture_comp = compress_wave(mix.float(), mixture_std, self.power)                                      # (B, N)

        z_eeg, eeg_frame_times = self.encode_eeg(eeg, subject)                                                      # (B, Te, d_eeg), 50 fps
        z_enc = self.enc(mixture_comp)                                                                              # (B, Nx, Tf) fast rate
        fused = self.fuse(z_enc.transpose(1, 2).unsqueeze(1), z_eeg, return_attn, eeg_frame_times)                 # z_aud as (B, 1, Tf, Nx), the EEG 50 fps -> the fast rate inside the fusion
        z_fused, attention_weights = fused if return_attn else (fused, None)                                        # (B, 1, Tf, Nx)
        pair_logit = None

        z_mask = self.dprnn(z_fused[:, 0].transpose(1, 2))                                                          # (B, Nx, Tf) ReLU mask: the separator runs at the encoder's frame rate
        z_enc = z_enc.float()
        z_masked = z_enc * z_mask

        if self.pair_gate:                                                                                          # the head reads the decoded open output (detached, no graph) and the EEG
            # autocast caches the low-precision copy of every weight it casts, including one made under no_grad (no grad_fn). The cache would then be reused by the final, gradient-carrying decoder
            # pass and the decoder weights would get no gradient (DDP: "parameters that were not used in producing loss"). Same autocast state, cache off, for the no-grad pass.
            device_type = mix.device.type
            with torch.no_grad(), torch.autocast(device_type, dtype=torch.get_autocast_dtype(device_type), enabled=torch.is_autocast_enabled(device_type), cache_enabled=False):
                open_wav = decompress_wave(self.dec(z_masked, num_samples), mixture_std, self.power)                # ungated output, the pair head reads it in the waveform domain
            pair_logit = self.pair_head(mix.float(), open_wav.float(), z_eeg, eeg_frame_times, mix_rep, z_fused if self.pair_zfused != "off" else None).float()       # (B,)
            gate_value = self.gate(pair_logit)[:, None, None]                                                       # (B, 1, 1)
            if self.mask_setup == "geometric":                                                                      # z_enc * mask^g
                with torch.autocast(mix.device.type, enabled=False):
                    z_masked = gate_mask(z_enc, z_mask, gate_value, self.mask_eps)
            else:
                z_masked = z_enc + gate_value * (z_masked - z_enc)

        estimate_comp = self.dec(z_masked, num_samples)                                                             # (B, N) power-compressed estimate
        self.last_est_comp = estimate_comp
        estimated_wav = decompress_wave(estimate_comp, mixture_std, self.power)                                     # (B, N)
        outputs = [estimated_wav] + ([None] if return_spec else []) + ([attention_weights] if return_attn else []) + ([pair_logit] if return_pair else [])
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def load_eeg_tower(ckpt_path, eeg_sr, device="cpu"):
    """
    Frozen EEG tower from a contrastive checkpoint (the `enc.eeg_tower.*` weights of best.pt / last.pt).
    ARGS:
       ckpt_path: [str], contrastive checkpoint
       eeg_sr: [int], sampling rate of the EEG arrays (the dataset's `eeg_sr`, 64 for the joint map)
       device: [str or torch.device], device of the tower
    Returns
       [tuple], (the frozen EEGTower in eval mode, the checkpoint's config dict)
    """
    from model.trace.eeg_modules import EEGTower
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

