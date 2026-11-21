"""
EEG-conditioned target speaker extraction (TSE) on top of the frozen contrastive EEG tower.

  mixture (B, N) @ 16 kHz
    -> STFT (n_fft = win = 400, hop = 160)            (B, 201, 501)  complex, 100 frames/s
    -> power-law-compressed [re, im] features         (B, 402, 501)
    -> audio encoder: 1x1 conv, then Conv1d(k=3, stride=2)   Z (B, C, 251)   50 frames/s (frame m = STFT frame 2m, t = 0.02 m s)

  EEG (B, T, 64) -> frozen EEGTower (resample to 150 Hz, patch 8 / stride 3) -> E (B, 248, 256)  50 frames/s (5 s clip)
    -> LayerNorm, Linear, time-align to Z, depthwise "lag" conv (+-300 ms) -> h (B, C, 251)

  fusion + separator: bottleneck(Z) -> [FiLM(h) -> DPRNN block] x n_blocks -> mask m (B, C, 251)
  decoder: ConvTranspose1d(k=3, stride=2) on Z*m -> (B, 3*201, 501): magnitude gate + phase rotation, a complex mask on the mixture STFT
    -> S_hat = X * M -> iSTFT -> wav (B, N)

The mask is applied to the INPUT STFT (not decoded from a 50 fps latent), so M = 1 reproduces the mixture exactly and phase is only
rotated, never regenerated.
"""
import torch
import torch.nn as nn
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


def compressed_feats(X, std, power=0.3):
    """(B, F, T) complex -> (B, 2F, T) real: magnitude^power with the original phase, after dividing by the signal std."""
    Xn = X / std
    c = Xn * Xn.abs().clamp_min(1e-8).pow(power - 1.0)
    return torch.cat([c.real, c.imag], dim=1)


# ------------------------------------------------------------------------------------------------- encoder / decoder
class AudioEncoder(nn.Module):
    """100 fps STFT features -> 50 fps latent. Frame m of the output sits on STFT frame 2m."""

    def __init__(self, n_in, C):
        super().__init__()
        self.inp = nn.Conv1d(n_in, C, 1)
        self.norm = nn.GroupNorm(1, C)
        self.act = nn.PReLU()
        self.down = nn.Conv1d(C, C, 3, stride=2, padding=1)       # T -> (T - 1) // 2 + 1

    def forward(self, x):
        return self.down(self.act(self.norm(self.inp(x))))


class AudioDecoder(nn.Module):
    """50 fps latent -> complex mask (B, F, T) at 100 fps. ConvTranspose1d(k=3, s=2, p=1) maps T -> 2T - 1 (= 501 for 251)."""

    def __init__(self, C, n_bins, max_mag=1.5):
        super().__init__()
        self.n_bins, self.max_mag = n_bins, max_mag
        self.up = nn.ConvTranspose1d(C, C, 3, stride=2, padding=1)
        self.norm = nn.GroupNorm(1, C)
        self.act = nn.PReLU()
        self.out = nn.Conv1d(C, 3 * n_bins, 1)

    def forward(self, z, T):
        y = self.act(self.norm(self.up(z)))
        if y.size(-1) < T:                                        # replicate the last frame if the grids differ by a frame
            y = F.pad(y, (0, T - y.size(-1)), mode="replicate")
        y = self.out(y[..., :T]).float()
        mag = self.max_mag * torch.sigmoid(y[:, :self.n_bins])                     # |M|: a ratio mask may exceed 1 where talkers cancel
        ph = y[:, self.n_bins:].reshape(y.size(0), 2, self.n_bins, T)
        ph = ph / ph.norm(dim=1, keepdim=True).clamp_min(1e-6)                      # unit (cos, sin) -> phase rotation
        return torch.complex(mag * ph[:, 0], mag * ph[:, 1])


# ------------------------------------------------------------------------------------------------------- EEG side
def align_time(x, T, mode="pad"):
    """x: (B, C, Te) -> (B, C, T). EEG and audio are both 50 fps, so the default only pads / crops (replicating the last frame);
    mode "interp" stretches linearly instead (use it only when the two rates really differ)."""
    if x.size(-1) == T:
        return x
    if mode == "interp":
        return F.interpolate(x, size=T, mode="linear", align_corners=False)
    if x.size(-1) < T:
        return F.pad(x, (0, T - x.size(-1)), mode="replicate")
    return x[..., :T]


class EEGConditioner(nn.Module):
    """Frozen-tower EEG features -> conditioning h (B, d, T) on the audio frame grid, with a lag conv spanning +-lag_kernel//2 frames
    (31 frames = +-300 ms at 50 fps), because the cortical response follows the audio by up to a few hundred ms."""

    def __init__(self, d_eeg, d, lag_kernel=31, mode="pad"):
        super().__init__()
        self.mode = mode
        self.norm = nn.LayerNorm(d_eeg)
        self.proj = nn.Linear(d_eeg, d)
        self.lag = nn.Conv1d(d, d, lag_kernel, padding=lag_kernel // 2, groups=d)
        self.mix = nn.Conv1d(d, d, 1)
        self.act = nn.GELU()

    def forward(self, E, T):
        h = align_time(self.proj(self.norm(E)).transpose(1, 2), T, self.mode)
        return h + self.mix(self.act(self.lag(h)))


class FiLM(nn.Module):
    """x * (1 + gamma(h)) + beta(h); zero-initialised, so the separator starts audio-only and the EEG is learned in."""

    def __init__(self, d_cond, ch):
        super().__init__()
        self.net = nn.Conv1d(d_cond, 2 * ch, 1)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def params(self, h):
        return self.net(h)                                        # (B, 2ch, T)

    @staticmethod
    def apply(x, p):
        g, b = p.chunk(2, dim=1)
        return x * (1 + g) + b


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


# ----------------------------------------------------------------------------------------------------------- model
class EEGTSE(nn.Module):
    def __init__(self, eeg_tower, d_eeg=256, n_fft=400, hop=160, C=256, N=128, H=128, K=16, n_blocks=4,
                 lag_kernel=31, film_every_block=True, freeze_eeg=True, eeg_align="pad", power=0.3):
        super().__init__()
        assert K % 2 == 0
        self.eeg_tower, self.freeze_eeg, self.power, self.K, self.P = eeg_tower, freeze_eeg, power, K, K // 2
        self.film_every_block = film_every_block
        if freeze_eeg:
            for p in self.eeg_tower.parameters():
                p.requires_grad_(False)
            self.eeg_tower.eval()
        self.stft = STFT(n_fft, hop)
        F_ = self.stft.n_bins
        self.enc = AudioEncoder(2 * F_, C)
        self.cond = EEGConditioner(d_eeg, C, lag_kernel, eeg_align)
        self.bottleneck = nn.Sequential(nn.GroupNorm(1, C), nn.Conv1d(C, N, 1))
        n_film = n_blocks if film_every_block else 1
        self.films = nn.ModuleList(FiLM(C, N) for _ in range(n_film))
        self.blocks = nn.ModuleList(DPRNNBlock(N, H) for _ in range(n_blocks))
        self.mask_head = nn.Sequential(nn.PReLU(), nn.Conv1d(N, C, 1), nn.Sigmoid())
        self.dec = AudioDecoder(C, F_)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_eeg:
            self.eeg_tower.eval()                                 # keep dropout / norm of the frozen tower off
        return self

    def encode_eeg(self, eeg, subject):
        if self.freeze_eeg:
            with torch.no_grad():
                return self.eeg_tower(eeg, subject)
        return self.eeg_tower(eeg, subject)

    def forward(self, mix, eeg, subject, return_spec=False):
        """mix (B, N) float, eeg (B, T, 64), subject (B,) global ids -> wav (B, N)."""
        N_samp = mix.size(-1)
        with torch.autocast(mix.device.type, enabled=False):
            X = self.stft(mix)                                    # (B, F, T) complex64
            feats = compressed_feats(X, mix.float().std(-1).clamp_min(1e-5)[:, None, None], self.power)
        E = self.encode_eeg(eeg, subject)
        z = self.enc(feats)                                       # (B, C, Tz) 50 fps
        Tz = z.size(-1)
        h = self.cond(E, Tz)                                      # (B, C, Tz)

        x = self.bottleneck(z)                                    # (B, N, Tz)
        xc, L = chunk(x, self.K, self.P)
        for i, blk in enumerate(self.blocks):
            if i == 0 or self.film_every_block:
                p, _ = chunk(self.films[i if self.film_every_block else 0].params(h), self.K, self.P)
                xc = FiLM.apply(xc, p)
            xc = blk(xc)
        x = overlap_add(xc, Tz, self.K, self.P, L)
        m = self.mask_head(x)                                     # (B, C, Tz) in (0, 1)

        with torch.autocast(mix.device.type, enabled=False):
            M = self.dec((z * m).float(), X.size(-1))             # complex mask (B, F, T)
            S = X * M
            wav = self.stft.inverse(S, N_samp)
        return (wav, S) if return_spec else wav


def load_eeg_tower(ckpt_path, eeg_sr, device="cpu"):
    """Frozen EEG tower from a contrastive checkpoint (the `enc.eeg_tower.*` weights of best.pt / last.pt).
    eeg_sr: sampling rate of the EEG arrays (the dataset's `eeg_sr`, 64 for the joint map). Returns (tower, config dict)."""
    from model.contrastive_encoders import EEGTower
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
