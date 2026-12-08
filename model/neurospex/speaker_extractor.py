"""
Author: Anurag Kumar
Created on: 2025-09-07
"""
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from .convtasnet_separator import TCNStack

class CrossAttention(nn.Module):
    """Cross-attention with (optionally) different query vs key/value dims.

    Paper (NeuroSpex, Eq. 7): Xca = CA(K=X, V=X, Q=Y'), where the speech mixture
    X is Nx=256-dim and the interpolated EEG reference Y' is Ny=64-dim. The output
    Xca has the same dimensionality as X (256). We therefore project the 64-dim
    query and the 256-dim key/value into a common embed_dim (=256) and output 256.
    """
    def __init__(self, embed_dim, num_heads=1, query_dim=None, kv_dim=None, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        query_dim = query_dim if query_dim is not None else embed_dim
        kv_dim = kv_dim if kv_dim is not None else embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads          # split embedding across heads
        self.attn_dropout = nn.Dropout(p=dropout)
        self.q_proj = nn.Linear(query_dim, embed_dim)
        self.k_proj = nn.Linear(kv_dim, embed_dim)
        self.v_proj = nn.Linear(kv_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_bins = None                           # int: keep the head-averaged attention pooled to (bins, bins) in self.attn (diagnostics)
        self.attn = None

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: The sequence to attend from (e.g., shape: [B, T_q, query_dim])
            key:   The sequence to attend to   (e.g., shape: [B, T_k, kv_dim])
            value: The values to attend to     (e.g., shape: [B, T_k, kv_dim])
            mask:  Optional attention mask (shape: [B, T_q, T_k])
        Returns:
            [B, T_q, embed_dim]
        """
        B, T_q, _ = query.shape
        _, T_k, _ = key.shape

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, float('-inf'))

        attn_weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        if self.attn_bins:
            self.attn = F.adaptive_avg_pool2d(attn_weights.detach().mean(1), self.attn_bins)      # (B, bins, bins)
        attended_values = torch.matmul(attn_weights, v)

        attended_values = attended_values.transpose(1, 2).contiguous().view(B, T_q, -1)
        output = self.out_proj(attended_values)
        return output

class CrossAttnTCNBlock(nn.Module):
    """One CA + TCN pair of the paper's speaker extractor (m of these are stacked).

    The block operates at the speech-mixture width (speech_ch = Nx = 256). The
    EEG reference (eeg_ch = Ny = 64) is used only as the cross-attention query.
    Xca = CA(K=X, V=X, Q=Y') is added to X (residual) and fed to the TCN.
    """
    def __init__(
            self,
            speech_ch,
            eeg_ch,
            tcn_channels,
            n_ca_heads=1,
            n_tcn_depth=8,
            n_tcn_repeats=1,
            tcn_kernel_size=3,
            dropout=0,
            causal=False
        ):
        super(CrossAttnTCNBlock, self).__init__()
        self.cross_attn = CrossAttention(
            embed_dim=speech_ch, num_heads=n_ca_heads,
            query_dim=eeg_ch, kv_dim=speech_ch, dropout=dropout)
        self.layer_norm = nn.LayerNorm(speech_ch)
        self.dropout = nn.Dropout(p=dropout)
        self.tcn = nn.ModuleList([])
        for _ in range(n_tcn_repeats):
            self.tcn.append(TCNStack(
                X=n_tcn_depth,
                P=tcn_kernel_size,
                B=speech_ch,
                H=tcn_channels,
                causal=causal
            ))
        self.prelu = nn.PReLU()

    def forward(self, speech_emb, eeg_emb):
        """
        speech_emb : (batch, T_x, speech_ch=256)
        eeg_emb    : (batch, T_x, eeg_ch=64), interpolated to T_x.
        """
        # Cross attention: query = EEG reference, key/value = speech mixture -> 256-dim
        attn_out = self.cross_attn(query=eeg_emb, key=speech_emb, value=speech_emb)
        # residual on the speech representation + LN
        attn_out = self.layer_norm(self.dropout(speech_emb + attn_out))

        # TCN (ConvTasNet stack with skip connections). We use BOTH the residual
        # output stream (x) and the accumulated skip connections: summing them
        # ensures every parameter (incl. the last block's residual sconv) receives
        # a gradient, which DDP requires (otherwise it errors on unused params).
        tcn_out = 0
        x = attn_out.transpose(1, 2)
        for _, tcn in enumerate(self.tcn):
            x, skip_i = tcn(x)
            tcn_out = tcn_out + skip_i
        tcn_out = tcn_out + x                      # include residual stream
        tcn_out = self.prelu(tcn_out.transpose(1, 2))
        return tcn_out

class SpeakerExtractor(nn.Module):
    def __init__(
        self, 
        eeg_ch, 
        speech_ch, 
        n_ca_blocks=4, 
        n_ca_heads=1, 
        n_tcn_depth=8, 
        n_tcn_repeats=1, 
        tcn_kernel_size=3, 
        tcn_channels=512, 
        dropout=0, 
        causal=False
    ):
        super(SpeakerExtractor, self).__init__()
        self.layer_norm = nn.LayerNorm(speech_ch)
        # Extractor operates at the speech width (Nx=256); EEG (Ny=64) is only the
        # cross-attention query. A 1x1 conv maps the final representation to the mask.
        self.ca_blocks = nn.ModuleList([
            CrossAttnTCNBlock(
                speech_ch=speech_ch,
                eeg_ch=eeg_ch,
                tcn_channels=tcn_channels,
                n_ca_heads=n_ca_heads,
                n_tcn_depth=n_tcn_depth,
                n_tcn_repeats=n_tcn_repeats,
                tcn_kernel_size=tcn_kernel_size,
                dropout=dropout,
                causal=causal) for _ in range(n_ca_blocks)
        ])
        self.mask_conv = nn.Conv1d(speech_ch, speech_ch, kernel_size=1, stride=1, bias=False)

    def interpolate(self, embedding, tgt_seq_len):
        embedding = embedding.transpose(1, 2) 
        # Perform linear interpolation
        interpolated_embedding = F.interpolate(
            embedding,
            size=tgt_seq_len,
            mode='linear',
            align_corners=False # Set to False for non-boundary-aligned interpolation
        )
        return interpolated_embedding

    def forward(self, speech_emb, eeg_emb):
        """
        speech_emb : (batch, T_x, 256)
        eeg_emb    : (batch, T_y, 64).
        """
        assert speech_emb.shape[-1] == 256, f"Speech EMB:{speech_emb.shape}"
        assert eeg_emb.shape[-1] == 64, f"EEG EMB:{eeg_emb.shape}"

        speech_emb = self.layer_norm(speech_emb)             # (B, T_x, 256)
        T_x = speech_emb.shape[1]

        # Interpolate EEG reference along time from T_y to T_x, keep 64-dim
        eeg_emb = self.interpolate(eeg_emb, T_x)             # (B, 64, T_x)
        eeg_emb = eeg_emb.permute(0, 2, 1)                   # (B, T_x, 64)

        # m cascaded CA + TCN blocks, progressively refining the 256-dim speech rep
        for _, ca_block in enumerate(self.ca_blocks):
            speech_emb = ca_block(speech_emb, eeg_emb)

        mask = F.relu(self.mask_conv(speech_emb.permute(0, 2, 1)))
        return mask.permute(0, 2, 1)