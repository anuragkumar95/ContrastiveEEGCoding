"""
Wav2Vec2 audio encoder for the contrastive stage.

(B, N) raw 16 kHz audio -> (B, F, d); 10 s = 160000 samples -> F = 499 frames at 50 Hz.
Audio in the KUL data is 8 kHz, so pass `in_sr=8000` and it is resampled to 16 kHz first.
"""
import torch
import torch.nn as nn
import torchaudio.functional as AF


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
