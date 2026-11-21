"""
Two-tower encoder for the contrastive adaptation phase.

EEG tower  : (B, T_eeg, 64) @ eeg_sr -> resample to 150 Hz -> patch encoder (8, stride 3)
             -> NeuroSpex EEGEncoder -> (B, 498, d) @ 50 Hz
Audio tower: (B, N) -> Wav2Vec2 -> (B, 499, d) @ 50 Hz
Both are cropped to a common length so frame i of each covers the same 20 ms.
"""
import torch
import torch.nn as nn
import torchaudio.functional as AF

from model.eeg_modules import EEGEncoder
from model.eeg_patch_encoder import EEGPatchEncoder
from model.audio_encoder import AudioEncoder

PATCH_LEN, STRIDE, TARGET_EEG_SR = 8, 3, 150      # 150 / 3 = 50 Hz = Wav2Vec2 frame rate


class EEGTower(nn.Module):
    def __init__(self, eeg_sr=128, n_ch=64, d=256, d_c=16, n_adcblocks=6, n_adcheads=2,
                 preconv_kernel_size=3, dconv_kernel_size=10, dropout=0.1, n_subjects=0, subj_layer=True, subj_dim=64, subj_mode="matrix", patch_norm="group"):
        super().__init__()
        self.eeg_sr = eeg_sr
        # Defossez et al. 2022 "Subject Layer": a per-subject matrix over the channels, no activation, applied AFTER the spatial mixing
        # and before the conv stack. The patch encoder itself emits subj_dim (=64) channels, M_s = I + W_s (W_s = 0 at init) acts on them
        # directly, and one Linear lifts to d, the width the conv stack (and the audio tower) uses.
        # subj_mode="embedding": instead of a matrix, a learnt per-subject vector e_s (zero at init) is ADDED to every time step of the
        # patch-encoder output (a subject "positional" embedding): x + e_s. Default "matrix" keeps old configs / checkpoints identical.
        assert subj_mode in ("matrix", "embedding"), subj_mode
        use_sl = n_subjects > 0 and subj_layer
        self.subj_mode = subj_mode
        self.subj_w = nn.Parameter(torch.zeros(n_subjects, subj_dim, subj_dim)) if use_sl and subj_mode == "matrix" else None
        self.subj_emb = nn.Parameter(torch.zeros(n_subjects, subj_dim)) if use_sl and subj_mode == "embedding" else None
        self.lift = nn.Linear(subj_dim, d) if use_sl else None
        self.patch = EEGPatchEncoder(n_ch, d_c, subj_dim if use_sl else d, PATCH_LEN, STRIDE, patch_norm)
        self.encoder = EEGEncoder(input_ch=d, n_adcheads=n_adcheads, n_adcblocks=n_adcblocks,
                                  preconv_kernel_size=preconv_kernel_size,
                                  dconv_kernel_size=dconv_kernel_size, dropout=dropout)

    def forward(self, eeg, subject=None):
        """eeg: (B, T, 64) at eeg_sr; subject: (B,) global subject ids (selects the Subject Layer matrix) or None"""
        if self.eeg_sr != TARGET_EEG_SR:
            eeg = AF.resample(eeg.transpose(1, 2).contiguous(), self.eeg_sr, TARGET_EEG_SR).transpose(1, 2)
        x = self.patch(eeg)                                 # (B, T', subj_dim): sensors fused into 64 channels
        if self.lift is not None:
            if subject is not None and self.subj_w is not None:      # Subject Layer: x @ M_s, M_s = I + W_s, learnt per subject
                x = x + torch.einsum("btc,bcd->btd", x, self.subj_w[subject.to(x.device).long()].to(x.dtype))
            elif subject is not None and self.subj_emb is not None:  # subject embedding: x + e_s, broadcast over time
                x = x + self.subj_emb[subject.to(x.device).long()].to(x.dtype).unsqueeze(1)
            x = self.lift(x)                                # (B, T', d)
        return self.encoder(x)                              # (B, T', d)


class ContrastiveEncoders(nn.Module):
    def __init__(self, eeg_sr=128, audio_sr=8000, d=256, pretrained="facebook/wav2vec2-base",
                 freeze_audio=True, audio_layer="last", audio_power=1.0, **eeg_kwargs):
        super().__init__()
        self.eeg_tower = EEGTower(eeg_sr=eeg_sr, d=d, **eeg_kwargs)
        self.audio_tower = AudioEncoder(d=d, pretrained=pretrained, in_sr=audio_sr,
                                        freeze=freeze_audio, layer=audio_layer, power_law=audio_power)

    def encode_eeg(self, eeg, subject=None):
        return self.eeg_tower(eeg, subject)

    def encode_audio(self, wav):
        return self.audio_tower(wav)

    def forward(self, eeg, wav, subject=None):
        e, a = self.encode_eeg(eeg, subject), self.encode_audio(wav)
        n = min(e.size(1), a.size(1))                      # 498 vs 499 for 10 s
        return e[:, :n], a[:, :n]
