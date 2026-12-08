"""
Author: Anurag Kumar
Created on: 2025-09-07
"""

import torch
import torch.nn as nn
import torch.nn.functional as F 
from .eeg_modules import EEGEncoder
from .speech_modules import SpeechEncoder, SpeechDecoder
from .speaker_extractor import SpeakerExtractor
#from .convtasnet import Separator


class NeuroSpex(nn.Module):
    def __init__(self, speech_encoder, eeg_encoder, speech_decoder, spk_ext):
        """NeuroSpex target-speaker extractor: EEG-conditioned mask on the speech encoder output.
        ARGS
           speech_encoder : kwargs of SpeechEncoder, dict
           eeg_encoder    : kwargs of EEGEncoder, dict
           speech_decoder : kwargs of SpeechDecoder, dict
           spk_ext        : kwargs of SpeakerExtractor, dict
        """
        super(NeuroSpex, self).__init__()
        self.eeg_encoder = EEGEncoder(**eeg_encoder)
        self.speech_encoder = SpeechEncoder(**speech_encoder)
        self.speech_decoder = SpeechDecoder(**speech_decoder)
        self.speaker_extractor = SpeakerExtractor(**spk_ext)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
   

    pair_gate = False                                             # no paired / unpaired head (TSETrainer / eval_tse interface)

    def light_state_dict(self):
        """state_dict of all weights (NeuroSpex has no frozen part)."""
        return self.state_dict()

    def load_light_state_dict(self, sd):
        """Load a checkpoint's weights (strict)."""
        return self.load_state_dict(sd)

    def forward(self, mixture, eeg, sub=None, return_spec=False, return_pair=False, mix_rep=1, return_attn=False, attn_bins=100, **kwargs):
        """Extract the attended speaker from the mixture.
        ARGS
           mixture : mixture waveform, float, (B, T_x)
           eeg     : EEG, float, (B, T_y, 64)
           sub, return_pair, mix_rep : unused (the TSETrainer interface), the model has no subject layer and no pair head
           return_spec : also return a None placeholder for the STFT (TRACE returns the estimate's complex STFT there), bool
           return_attn : also return the cross-attention of every CA block, averaged over heads and pooled to attn_bins x attn_bins, bool
           attn_bins   : pooled size of the returned attention, int
        Returns
           Estimated attended-speaker waveform, float, (B, T_x); a tuple (waveform[, None if return_spec][, attention (B, n_ca_blocks, attn_bins, attn_bins) if return_attn]) otherwise;
           attention rows = EEG frames (query), columns = speech frames (key), both interpolated to the speech frame rate
        """
        cas = [b.cross_attn for b in self.speaker_extractor.ca_blocks]
        for ca in cas:
            ca.attn_bins = attn_bins if return_attn else None
        # Encode
        eeg_emb = self.eeg_encoder(eeg)
        speech_emb = self.speech_encoder(mixture).permute(0, 2, 1)
        
        # Get speaker mask
        mask = self.speaker_extractor(speech_emb, eeg_emb)
        spk_out = mask * speech_emb

        # Decode
        est_source = self.speech_decoder(spk_out)

        # T changed after conv1d in encoder, fix it here
        T_origin = mixture.size(-1)
        T_conv = est_source.size(-1)
        est_source = F.pad(est_source, (0, T_origin - T_conv))
        out = [est_source] + ([None] if return_spec else []) + ([torch.stack([ca.attn for ca in cas], 1)] if return_attn else [])
        for ca in cas:
            ca.attn_bins, ca.attn = None, None
        return out[0] if len(out) == 1 else tuple(out)
