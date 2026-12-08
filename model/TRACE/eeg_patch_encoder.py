"""
Per-channel EEG patch encoder.

(B, T, C) -> (B, T', d), T' = floor((T - patch_len) / stride) + 1.
Each channel is patched independently with shared weights (8-sample patches, stride 3),
tagged with a learned channel embedding, then fused across channels into d dims.
At 150 Hz input the output rate is 150 / 3 = 50 Hz (matches Wav2Vec2).
"""
import torch
import torch.nn as nn


class EEGPatchEncoder(nn.Module):
    def __init__(self, n_ch=64, d_c=16, d=256, patch_len=8, stride=3, patch_norm="group"):
        super().__init__()
        assert patch_norm in ("group", "layer"), patch_norm
        self.patch_norm_kind = patch_norm
        self.n_ch, self.patch_len, self.stride = n_ch, patch_len, stride
        self.conv = nn.Conv1d(1, d_c, kernel_size=patch_len, stride=stride)
        # "group" (default, old checkpoints): GroupNorm(1, d_c) = norm over (d_c, T') per (window, channel): removes each channel's per-window
        # amplitude. "layer": LayerNorm over the d_c filter responses of each token only, no window statistics (amplitude/timing preserved).
        # Both hold weight/bias of shape (d_c,), so the state-dict keys are identical either way.
        self.patch_norm = nn.GroupNorm(1, d_c) if patch_norm == "group" else nn.LayerNorm(d_c)
        self.act = nn.GELU()
        self.ch_emb = nn.Parameter(torch.zeros(n_ch, d_c))
        nn.init.normal_(self.ch_emb, std=0.02)
        self.proj = nn.Linear(n_ch * d_c, d)
        self.out_norm = nn.LayerNorm(d)

    @staticmethod
    def out_len(T, patch_len=8, stride=3):
        return (T - patch_len) // stride + 1

    def forward(self, x):
        """x: (B, T, C) -> (B, T', d)"""
        B, T, C = x.shape
        assert C == self.n_ch, f"expected {self.n_ch} channels, got {C}"
        x = x.permute(0, 2, 1).reshape(B * C, 1, T)          # channels folded into batch
        x = self.conv(x)                                     # (B*C, d_c, T')
        x = self.patch_norm(x) if self.patch_norm_kind == "group" else self.patch_norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.act(x)
        Tp = x.shape[-1]
        x = x.reshape(B, C, -1, Tp).permute(0, 3, 1, 2)      # (B, T', C, d_c)
        x = x + self.ch_emb                                  # channel identity
        return self.out_norm(self.proj(x.flatten(2)))        # (B, T', d)
