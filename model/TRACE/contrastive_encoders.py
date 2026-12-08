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

from model.TRACE.eeg_modules import EEGEncoder
from model.TRACE.eeg_patch_encoder import EEGPatchEncoder
from model.TRACE.audio_encoder import Wav2Vec2Encoder

PATCH_LEN, STRIDE, TARGET_EEG_SR = 8, 3, 150      # 150 / 3 = 50 Hz = Wav2Vec2 frame rate


class EEGTower(nn.Module):
    def __init__(self, eeg_sr=128, n_ch=64, d=256, d_c=16, n_adcblocks=6, n_adcheads=2,
                 preconv_kernel_size=3, dconv_kernel_size=10, dropout=0.1, n_subjects=0, subj_layer=True, subj_dim=64, subj_mode="matrix", patch_norm="group"):
        """EEG tower: patch encoder -> optional per-subject layer -> linear lift to d -> conv stack.
        ARGS
           eeg_sr, n_ch, d, d_c, n_adcblocks, n_adcheads, preconv_kernel_size, dconv_kernel_size, dropout : architecture sizes
           n_subjects : number of subjects (0 disables the subject layer), int
           subj_layer : use the per-subject layer, bool
           subj_dim   : width the subject layer acts in, int
           subj_mode  : 'matrix' (x + x @ W_s, Defossez et al. 2022) or 'embedding' (x + e_s), str
           patch_norm : patch-encoder norm, 'group' or 'layer'
        """
        super().__init__()
        self.eeg_sr = eeg_sr
        # per-subject params start at zero, so the layer is the identity at init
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
        """Encode EEG windows to 50 Hz embeddings.
        ARGS
           eeg     : EEG windows at eeg_sr, tensor (B, T, 64)
           subject : global subject ids selecting the subject layer, tensor (B,) or None
        Returns
           Embeddings, tensor (B, T', d) with T' = 498 for 10 s
        """
        if self.eeg_sr != TARGET_EEG_SR:
            eeg = AF.resample(eeg.transpose(1, 2).contiguous(), self.eeg_sr, TARGET_EEG_SR).transpose(1, 2)
        x = self.patch(eeg)                                 # (B, T', subj_dim)
        if self.lift is not None:
            if subject is not None and self.subj_w is not None:      # x @ (I + W_s)
                x = x + torch.einsum("btc,bcd->btd", x, self.subj_w[subject.to(x.device).long()].to(x.dtype))
            elif subject is not None and self.subj_emb is not None:  # x + e_s, broadcast over time
                x = x + self.subj_emb[subject.to(x.device).long()].to(x.dtype).unsqueeze(1)
            x = self.lift(x)                                # (B, T', d)
        return self.encoder(x)                              # (B, T', d)


class ContrastiveEncoders(nn.Module):
    def __init__(self, eeg_sr=128, audio_sr=8000, d=256, pretrained="facebook/wav2vec2-base",
                 freeze_audio=True, audio_layer="last", audio_power=1.0, **eeg_kwargs):
        """Build the EEG and audio towers.
        ARGS
           eeg_sr, audio_sr : sampling rates (Hz), int
           d                : shared embedding width, int
           pretrained, freeze_audio, audio_layer, audio_power : audio-tower options, see Wav2Vec2Encoder
           eeg_kwargs       : forwarded to EEGTower
        """
        super().__init__()
        self.eeg_tower = EEGTower(eeg_sr=eeg_sr, d=d, **eeg_kwargs)
        self.audio_tower = Wav2Vec2Encoder(d=d, pretrained=pretrained, in_sr=audio_sr,
                                        freeze=freeze_audio, layer=audio_layer, power_law=audio_power)

    def encode_eeg(self, eeg, subject=None):
        """Encode EEG windows.
        ARGS
           eeg     : tensor (B, T, 64)
           subject : global subject ids, tensor (B,) or None
        Returns
           Embeddings, tensor (B, T', d)
        """
        return self.eeg_tower(eeg, subject)

    def encode_audio(self, wav):
        """Encode audio windows.
        ARGS
           wav : waveforms at audio_sr, tensor (B, N)
        Returns
           Embeddings, tensor (B, F, d)
        """
        return self.audio_tower(wav)

    def forward(self, eeg, wav, subject=None):
        """Encode both modalities and crop to a common length.
        ARGS
           eeg     : tensor (B, T, 64)
           wav     : tensor (B, N)
           subject : global subject ids, tensor (B,) or None
        Returns
           (EEG, audio) embeddings, tensors (B, F, d) each
        """
        e, a = self.encode_eeg(eeg, subject), self.encode_audio(wav)
        n = min(e.size(1), a.size(1))                      # 498 vs 499 for 10 s
        return e[:, :n], a[:, :n]
