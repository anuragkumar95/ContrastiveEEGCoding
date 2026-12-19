"""
Author: Anurag Kumar
Created on: 2025-09-07
"""
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF

PATCH_LEN, STRIDE, TARGET_EEG_SR = 8, 3, 150      # 150 / 3 = 50 Hz = Wav2Vec2 frame rate


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        x = x.permute(1, 0, 2).contiguous()
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads          # split embedding across heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # project then split into heads: [B, T, E] -> [B, H, T, head_dim]
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, float('-inf'))

        attn_weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        attended_values = torch.matmul(attn_weights, v)     # [B, H, T, head_dim]

        attended_values = attended_values.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(attended_values)
        return output

class ADCBlock(nn.Module):
    def __init__(
        self, 
        input_ch, 
        num_heads=1, 
        kernel_size=3, 
        dropout=0.1):
        super(ADCBlock, self).__init__()
        self.mha = MultiHeadAttention(embed_dim=input_ch, num_heads=num_heads, dropout=dropout)
        self.mha_norm = nn.LayerNorm(input_ch)
        self.depth_conv = nn.Conv1d(input_ch, input_ch, kernel_size=kernel_size, stride=1, padding='same', groups=input_ch)
        self.depth_norm = nn.LayerNorm(input_ch)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # MHA step
        x = self.mha_norm(self.dropout(x + self.mha(x)))
   
        # Depth Conv step
        x = x.permute(0, 2, 1)  
        x = self.depth_norm((x + self.depth_conv(x)).permute(0, 2, 1))
        return x
            
class EEGEncoder(nn.Module):
    def __init__(
        self, 
        input_ch, 
        n_adcheads=2, 
        n_adcblocks=1, 
        preconv_kernel_size=3,
        dconv_kernel_size=10, 
        dropout=0.1
        ):
        super(EEGEncoder, self).__init__()
        
        self.pos_enc = PositionalEncoding(d_model=input_ch, dropout=dropout)
        self.pre_conv = nn.Conv1d(input_ch, input_ch, kernel_size=preconv_kernel_size, stride=1, padding='same')
        self.ADCBlocks = nn.ModuleList()
        for _ in range(n_adcblocks):
            self.ADCBlocks.append(ADCBlock(input_ch=input_ch, num_heads=n_adcheads, kernel_size=dconv_kernel_size, dropout=dropout))

    def forward(self, x):
        # x: (B, T_y, C=64). preConv over time, add positional encoding, then AdC blocks.
        x = F.relu(self.pre_conv(x.transpose(1, 2))).transpose(1, 2)
        x = self.pos_enc(x.transpose(0, 1))   # (T,B,C) -> pos-encode -> (B,T,C)
        for adc_block in self.ADCBlocks:
            x = adc_block(x)
        return x


class EEGPatchEncoder(nn.Module):
    def __init__(self, n_ch=64, d_c=16, d=256, patch_len=8, stride=3, patch_norm="group"):
        super().__init__()
        assert patch_norm in ("group", "layer"), patch_norm
        self.patch_norm_kind = patch_norm
        self.n_ch, self.patch_len, self.stride = n_ch, patch_len, stride
        self.conv = nn.Conv1d(1, d_c, kernel_size=patch_len, stride=stride)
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


# ============================================================================================ EEG tower (patch encoder + subject layer + EEG encoder)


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
