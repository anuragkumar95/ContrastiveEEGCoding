
import torch.nn as nn

from model.trace.eeg_modules import EEGTower
from model.trace.audio_modules import Wav2Vec2Encoder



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
