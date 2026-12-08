"""
Author: Anurag Kumar
Created on: 2025-09-07
"""
import torch
import math
import torch.nn as nn
import torch.nn.functional as F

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