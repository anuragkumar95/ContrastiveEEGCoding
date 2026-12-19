import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF


# ============================================================================================ wav2vec2 tower (contrastive stage, TSE pair head)
class _DummyW2V(nn.Module):
    """Test stand-in with Wav2Vec2's frame geometry (receptive field 400, stride 320 -> 499 frames / 10 s)."""
    def __init__(self):
        """Create the stand-in conv backbone."""
        super().__init__()
        from types import SimpleNamespace
        self.config = SimpleNamespace(num_hidden_layers=12, hidden_size=768)
        self.conv = nn.Conv1d(1, 768, 400, 320)

    def forward(self, wav, output_hidden_states=False):
        """Mimic the HF Wav2Vec2Model output.
        ARGS
           wav                  : waveforms, tensor (B, N)
           output_hidden_states : ignored (hidden_states is always filled), bool
        Returns
           Namespace with last_hidden_state (B, F, 768) and hidden_states (13 copies)
        """
        from types import SimpleNamespace
        h = self.conv(wav.unsqueeze(1)).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=h, hidden_states=[h] * 13)


class Wav2Vec2Encoder(nn.Module):
    def __init__(self, d=256, pretrained="facebook/wav2vec2-base", in_sr=16000,
                 freeze=True, layer="last", power_law=1.0):
        """Wav2Vec2 backbone, hidden-state selection and projection to d.
        ARGS
           d          : output width, int
           pretrained : HF model id / path, or 'dummy' for tests, str
           in_sr      : input sampling rate (Hz), int
           freeze     : freeze the backbone, bool
           layer      : 'last' | 'last4' | 'weighted' | 'mean:a-b' | int | list of int (hidden-state index 0 = CNN output, 1..n = transformer layers)
           power_law  : sign(x)|x|^p applied to the waveform (1 = off), float
        """
        super().__init__()
        self.in_sr = in_sr
        self.power_law = float(power_law)
        if pretrained == "dummy":
            self.w2v = _DummyW2V()
        else:
            from transformers import Wav2Vec2Model   # lazy: EEG-only runs don't need it
            self.w2v = Wav2Vec2Model.from_pretrained(pretrained)
        self.freeze = freeze
        if freeze:
            self.w2v.requires_grad_(False)
            self.w2v.eval()
        n_layers = self.w2v.config.num_hidden_layers + 1
        if layer == "last":
            self.layer_idx = None
        elif layer == "last4":                       # fixed mean of the last four layers (Defossez et al. 2022)
            self.layer_idx = list(range(n_layers - 4, n_layers))
        elif layer == "weighted":
            self.layer_idx = list(range(n_layers))
        elif isinstance(layer, str) and layer.startswith("mean:"):
            # fixed mean of explicit hidden-state indices, e.g. "mean:14-18" or "mean:14,15,16"
            self.layer_idx = []
            for part in layer[5:].split(","):
                lo, _, hi = part.strip().partition("-")
                self.layer_idx += list(range(int(lo), int(hi or lo) + 1))
        elif isinstance(layer, int):
            self.layer_idx = [layer]
        else:
            self.layer_idx = [int(i) for i in layer]
        assert self.layer_idx is None or all(0 <= i < n_layers for i in self.layer_idx), (layer, n_layers)
        self.fixed_avg = layer == "last4" or (isinstance(layer, str) and layer.startswith("mean:"))
        self.layer_w = nn.Parameter(torch.zeros(len(self.layer_idx))) if self.layer_idx and len(self.layer_idx) > 1 and not self.fixed_avg else None
        self.proj = nn.Linear(self.w2v.config.hidden_size, d)
        self.norm = nn.LayerNorm(d)

    def train(self, mode=True):
        """Set train / eval mode, keeping a frozen backbone in eval mode (no dropout / masking).
        ARGS
           mode : True for train mode, bool
        Returns
           The module, Wav2Vec2Encoder
        """
        super().train(mode)
        if self.freeze:
            self.w2v.eval()
        return self

    def forward(self, wav):
        """Encode waveforms to 50 Hz embeddings.
        ARGS
           wav : waveforms at in_sr, tensor (B, N) or (B, 1, N)
        Returns
           Embeddings, tensor (B, F, d) with F = 499 for 10 s
        """
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        if self.in_sr != 16000:
            wav = AF.resample(wav, self.in_sr, 16000)
        if self.power_law != 1.0:                    # amplitude compression
            wav = torch.sign(wav) * wav.abs().pow(self.power_law)
        wav = (wav - wav.mean(-1, keepdim=True)) / (wav.std(-1, keepdim=True) + 1e-7)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            out = self.w2v(wav, output_hidden_states=self.layer_idx is not None)
        if self.layer_idx is None:
            h = out.last_hidden_state
        elif self.fixed_avg:
            h = torch.stack([out.hidden_states[i] for i in self.layer_idx], 0).mean(0)
        elif self.layer_w is None:
            h = out.hidden_states[self.layer_idx[0]]
        else:
            hs = torch.stack([out.hidden_states[i] for i in self.layer_idx], 0)           # (L, B, F, 768)
            h = (torch.softmax(self.layer_w, 0)[:, None, None, None] * hs).sum(0)
        return self.norm(self.proj(h))

    def layer_weights(self):
        """Return the learned layer mix.
        Returns
           {layer index: softmax weight}, or None when the mix is fixed, dict or None
        """
        if self.layer_w is None:
            return None
        return dict(zip(self.layer_idx, torch.softmax(self.layer_w.detach().float(), 0).cpu().tolist()))


# ----------------------------------------------------------------------------------------------------------------- STFT


def load_audio_tower(ckpt_path, audio_sr, device="cpu"):
    """
    Frozen audio tower (wav2vec2 + projection head) from a contrastive checkpoint (the `enc.audio_tower.*` weights), built from the checkpoint's own model config (backbone, layer mix, power law, d).
    The wav2vec2 backbone is taken from the checkpoint when it holds it, otherwise from the HF id (HF_HUB_OFFLINE needs it cached).
    ARGS:
       ckpt_path: [str], contrastive checkpoint
       audio_sr: [int], sampling rate of the waveforms fed to the tower (the dataset's `audio_sr`)
       device: [str or torch.device], device of the tower
    Returns
       [nn.Module], the frozen tower in eval mode
    """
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

# ============================================================================================ waveform encoder / decoder (TSE)

def overlap_and_add(signal, frame_step):
    """Reconstruct a signal from overlapping frames (copy of model/neurospex/speech_modules.overlap_and_add).
    ARGS:
       signal: [torch.Tensor], frames, shape (..., frames, frame_length)
       frame_step: [int], offset between consecutive frames (<= frame_length)
    Returns
       [torch.Tensor], shape (..., (frames - 1) * frame_step + frame_length)
    """
    dev = signal.device
    outer_dimensions = signal.size()[:-2]
    frames, frame_length = signal.size()[-2:]
    subframe_length = math.gcd(frame_length, frame_step)
    subframe_step = frame_step // subframe_length
    subframes_per_frame = frame_length // subframe_length
    output_size = frame_step * (frames - 1) + frame_length
    output_subframes = output_size // subframe_length
    subframe_signal = signal.reshape(*outer_dimensions, -1, subframe_length)
    frame = torch.arange(0, output_subframes, device=dev).unfold(0, subframes_per_frame, subframe_step).contiguous().view(-1)
    result = signal.new_zeros(*outer_dimensions, output_subframes, subframe_length)
    result.index_add_(-2, frame, subframe_signal)
    return result.view(*outer_dimensions, -1)


def prime_factors(n):
    """Prime factors of n in ascending order (1 -> []): the strides of the rate converters.
    ARGS:
       n: [int], positive integer
    Returns
       [list], prime factors with multiplicity
    """
    out, p = [], 2
    while n > 1:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out


def compress_wave(x, std, power=0.3):
    """Power-law compression of a waveform, sign(x) |x / std|^power (std = the mixture's standard deviation: one scale per window, shared by the mixture and both sources).
    ARGS:
       x: [torch.Tensor], waveforms, shape (B, N)
       std: [torch.Tensor], shape (B, 1)
       power: [float], compression exponent
    Returns
       [torch.Tensor], compressed waveforms, shape (B, N)
    """
    return torch.sign(x) * (x.abs() / std).clamp_min(1e-8).pow(power)


def decompress_wave(y, std, power=0.3):
    """Inverse of compress_wave: sign(y) |y|^(1 / power) std.
    ARGS:
       y: [torch.Tensor], compressed waveforms, shape (B, N)
       std: [torch.Tensor], shape (B, 1)
       power: [float], compression exponent
    Returns
       [torch.Tensor], waveforms, shape (B, N)
    """
    return torch.sign(y) * y.abs().pow(1.0 / power) * std


class WaveEncoder(nn.Module):
    """NeuroSpex speech encoder: Conv1d(1, Nx, L, stride L/2, padding L/2, no bias) + ReLU, (B, N) -> (B, Nx, N / (L/2) + 1)."""

    def __init__(self, Nx=256, L=20):
        """
        ARGS:
           Nx: [int], encoder channels
           L: [int], kernel length in samples (the stride is L / 2)
        """
        super().__init__()
        self.L, self.hop = L, L // 2
        self.conv1d = nn.Conv1d(1, Nx, kernel_size=L, stride=self.hop, padding=self.hop, bias=False)

    def forward(self, x):
        """
        ARGS:
           x: [torch.Tensor], waveform, shape (B, N)
        Returns
           [torch.Tensor], latent, shape (B, Nx, Tf)
        """
        return F.relu(self.conv1d(x.unsqueeze(1)))


class WaveDecoder(nn.Module):
    """NeuroSpex speech decoder: Linear(Nx -> L) per frame + overlap-add with hop L/2, cropped / zero-padded to the input length."""

    def __init__(self, Nx=256, L=20):
        """
        ARGS:
           Nx: [int], latent channels
           L: [int], frame length in samples (the hop is L / 2)
        """
        super().__init__()
        self.hop = L // 2
        self.linear = nn.Linear(Nx, L)

    def forward(self, z, n_samples):
        """
        ARGS:
           z: [torch.Tensor], latent, shape (B, Nx, Tf)
           n_samples: [int], length of the output waveform
        Returns
           [torch.Tensor], waveform, shape (B, n_samples), fp32
        """
        y = overlap_and_add(self.linear(z.transpose(1, 2)).float(), self.hop)
        return F.pad(y, (0, n_samples - y.size(-1)))                  # a negative pad crops the end, a positive one zero-pads


class RateCompressor(nn.Module):
    """Encoder frames (B, Nx, Tf) at the fast rate -> (B, 1, T50, C) at 50 fps: one strided conv stage per prime factor of `ratio` (kernel 2s + 1, stride s, GroupNorm, PReLU), then Linear(Nx -> C) + LayerNorm. T50 = Tf divided by `ratio`, rounded up stage by stage."""

    def __init__(self, Nx=256, C=256, ratio=32):
        """
        ARGS:
           Nx: [int], encoder channels
           C: [int], latent channels of the fusion
           ratio: [int], fast frame rate / 50 (>= 1)
        """
        super().__init__()
        self.strides = prime_factors(ratio)
        self.stages = nn.ModuleList(nn.Sequential(nn.Conv1d(Nx, Nx, 2 * s + 1, stride=s, padding=s), nn.GroupNorm(1, Nx), nn.PReLU()) for s in self.strides)
        self.proj, self.norm = nn.Linear(Nx, C), nn.LayerNorm(C)

    def forward(self, z):
        """
        ARGS:
           z: [torch.Tensor], encoder latent, shape (B, Nx, Tf)
        Returns
           [torch.Tensor], shape (B, 1, T50, C)
        """
        for stage in self.stages:
            z = stage(z)
        return self.norm(self.proj(z.transpose(1, 2))).unsqueeze(1)
