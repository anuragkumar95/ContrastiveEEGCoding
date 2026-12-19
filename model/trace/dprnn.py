"""
Dual-path RNN separator copied from NeuroHeed (EEG_SpeakerExtractor/NeuroHeed/Models/neuroheed.py, class `rnn` + `Dual_RNN_Block`; modified from
https://github.com/JusperLee/Dual-Path-RNN-Pytorch, Copyright 2020 Kai Li, Apache-2.0), used by TRACE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class DualRNNBlock(nn.Module):
    """Intra-chunk RNN then inter-chunk RNN (NeuroHeed's Dual_RNN_Block, bidirectional LSTM, no dropout)."""

    def __init__(self, out_channels, hidden_channels, rnn_type="LSTM", dropout=0, bidirectional=True):
        """
        ARGS:
           out_channels: [int], feature channels of the block (the bottleneck B)
           hidden_channels: [int], RNN hidden size per direction (H)
           rnn_type: [str], 'LSTM' | 'GRU' | 'RNN'
           dropout: [float], dropout between RNN layers (a single layer: unused)
           bidirectional: [bool], bidirectional RNNs
        """
        super().__init__()
        self.intra_rnn = getattr(nn, rnn_type)(out_channels, hidden_channels, 1, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        self.inter_rnn = getattr(nn, rnn_type)(out_channels, hidden_channels, 1, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        self.intra_norm = nn.GroupNorm(1, out_channels, eps=1e-8)
        self.inter_norm = nn.GroupNorm(1, out_channels, eps=1e-8)
        self.intra_linear = nn.Linear(hidden_channels * 2 if bidirectional else hidden_channels, out_channels)
        self.inter_linear = nn.Linear(hidden_channels * 2 if bidirectional else hidden_channels, out_channels)

    def forward(self, x):
        """
        ARGS:
           x: [torch.Tensor], chunked sequence, shape (B, N, K, S)
        Returns
           [torch.Tensor], shape (B, N, K, S)
        """
        B, N, K, S = x.shape
        intra_rnn = x.permute(0, 3, 2, 1).contiguous().view(B * S, K, N)                                  # [BS, K, N]
        intra_rnn, _ = self.intra_rnn(intra_rnn)
        intra_rnn = self.intra_linear(intra_rnn.contiguous().view(B * S * K, -1)).view(B * S, K, -1)
        intra_rnn = intra_rnn.view(B, S, K, N).permute(0, 3, 2, 1).contiguous()                           # [B, N, K, S]
        intra_rnn = self.intra_norm(intra_rnn) + x

        inter_rnn = intra_rnn.permute(0, 2, 3, 1).contiguous().view(B * K, S, N)                          # [BK, S, N]
        inter_rnn, _ = self.inter_rnn(inter_rnn)
        inter_rnn = self.inter_linear(inter_rnn.contiguous().view(B * S * K, -1)).view(B * K, S, -1)
        inter_rnn = inter_rnn.view(B, K, S, N).permute(0, 3, 1, 2).contiguous()                           # [B, N, K, S]
        return self.inter_norm(inter_rnn) + intra_rnn


class DPRNN(nn.Module):
    """NeuroHeed's DPRNN mask estimator without the EEG branch: (B, Nx, T) -> mask (B, Nx, T), ReLU output."""

    def __init__(self, Nx=256, bottleneck=64, hidden=128, K=100, n_blocks=6):
        """
        ARGS:
           Nx: [int], channels of the input and of the mask (the encoder channels N)
           bottleneck: [int], channels inside the dual-path blocks (B)
           hidden: [int], RNN hidden size per direction (H)
           K: [int], chunk length in frames (even), hop K / 2
           n_blocks: [int], number of dual-path blocks (R)
        """
        super().__init__()
        assert K % 2 == 0, f"chunk length K must be even, got {K}"
        self.K, self.grad_ckpt = K, False                          # grad_ckpt is set by build_tse (model.grad_ckpt)
        self.layer_norm = nn.GroupNorm(1, Nx, eps=1e-8)
        self.bottleneck_conv1x1 = nn.Conv1d(Nx, bottleneck, 1, bias=False)
        self.dual_rnn = nn.ModuleList(DualRNNBlock(bottleneck, hidden) for _ in range(n_blocks))
        self.prelu = nn.PReLU()
        self.mask_conv1x1 = nn.Conv1d(bottleneck, Nx, 1, bias=False)
        for p in self.parameters():                                # NeuroHeed initialises every weight matrix this way
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def forward(self, x):
        """
        ARGS:
           x: [torch.Tensor], input features, shape (B, Nx, T)
        Returns
           [torch.Tensor], mask >= 0, shape (B, Nx, T)
        """
        x = self.bottleneck_conv1x1(self.layer_norm(x))                                                   # [B, bottleneck, T]
        x, gap = self._segmentation(x, self.K)                                                            # [B, bottleneck, K, S]
        ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.dual_rnn:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) if ckpt else blk(x)
        x = self._over_add(x, gap)                                                                        # [B, bottleneck, T]
        return F.relu(self.mask_conv1x1(self.prelu(x)))

    @staticmethod
    def _padding(input, K):
        """Pad the time axis by `gap` so the chunks tile it, then by K / 2 on both sides. input (B, N, L) -> (padded, gap)."""
        B, N, L = input.shape
        P = K // 2
        gap = K - (P + L % K) % K
        if gap > 0:
            input = torch.cat([input, input.new_zeros(B, N, gap)], dim=2)
        pad = input.new_zeros(B, N, P)
        return torch.cat([pad, input, pad], dim=2), gap

    @classmethod
    def _segmentation(cls, input, K):
        """Split (B, N, L) into 50 %-overlapping chunks: (B, N, K, S), S = number of chunks."""
        B, N, L = input.shape
        P = K // 2
        input, gap = cls._padding(input, K)
        input1 = input[:, :, :-P].contiguous().view(B, N, -1, K)
        input2 = input[:, :, P:].contiguous().view(B, N, -1, K)
        return torch.cat([input1, input2], dim=3).view(B, N, -1, K).transpose(2, 3).contiguous(), gap

    @staticmethod
    def _over_add(input, gap):
        """Overlap-add the chunks (B, N, K, S) back to (B, N, L)."""
        B, N, K, S = input.shape
        P = K // 2
        input = input.transpose(2, 3).contiguous().view(B, N, -1, K * 2)
        input1 = input[:, :, :, :K].contiguous().view(B, N, -1)[:, :, P:]
        input2 = input[:, :, :, K:].contiguous().view(B, N, -1)[:, :, :-P]
        input = input1 + input2
        return input[:, :, :-gap] if gap > 0 else input
