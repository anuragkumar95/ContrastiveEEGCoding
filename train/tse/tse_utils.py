"""
Helpers of the TSE stage: SI-SDR and STFT losses, the paired / unpaired row builders, the pair-head BCE, the model builder, the
evaluation sampler and the figures (pair density, fixed-trial cross-attention maps). Pure functions: no trainer state.
"""
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler

from Data.contrastive_dataset import mix_gains
from model.trace.audio_modules import load_audio_tower
from model.trace.tse_model import TRACE, load_eeg_tower


BASELINES = ("neurospex", "m3anet")                   # archs trained from scratch on the raw waveform: no frozen contrastive encoder (enc_ckpt), no STFT, no pair head
PAIR_LOSSES = ("sisdr+pair_ce", "sisdr+pair_adv")      # the loss modes with the paired / unpaired triplets, the pair head and the gate


def si_sdr(est, ref, eps=1e-8):
    """Scale-invariant SDR in dB.
    ARGS
       est : estimated waveforms, tensor (B, N)
       ref : reference waveforms, tensor (B, N)
       eps : numerical floor, float
    Returns
       SI-SDR per row, tensor (B,)
    """
    est, ref = est - est.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10(proj.pow(2).sum(-1) / ((est - proj).pow(2).sum(-1) + eps) + eps)


def info_nce_loss(eeg_feat, audio_feat, tau=0.1):
    """InfoNCE between the EEG and the audio-mask feature vectors of a batch, as in the published M3ANet (util.info_nce_loss, vectorised): the positive of row i is row i of the other
    modality (cosine similarity / tau), the negatives are the other rows of the batch; -mean(log(pos / (pos + sum of the negatives))).
    ARGS
       eeg_feat, audio_feat : (B, D) feature vectors
       tau                  : temperature, float
    Returns
       Scalar loss
    """
    e, a = F.normalize(eeg_feat.float(), dim=-1), F.normalize(audio_feat.float(), dim=-1)
    sim = torch.exp(e @ a.T / tau)                                 # (B, B), [i, j] = exp(cos(eeg_i, audio_j) / tau)
    pos = sim.diagonal()
    return -torch.log(pos / (pos + sim.sum(1) - pos)).mean()


def to_dev(b, dev):
    """Move the tensors of a flat batch dict to a device.
    ARGS
       b   : batch, dict of tensors and other objects
       dev : target device, torch.device
    Returns
       The same dict with tensors on the device
    """
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def make_pairs(b):
    """Unpack a TSE batch into the attended pairs (target = attended source, other = the interferer) and the unpaired EEG.
    ARGS
       b : batch from TSEDataset, dict of tensors
    Returns
       (mixture, eeg, subject, target, other, valid, eeg_unpaired, subject_unpaired); the last two are None without unpaired EEG
    """
    eu = b["eeg_unp"] if "eeg_unp" in b else None
    su = b["subject_unp"].long() if "subject_unp" in b else None
    return b["mixture"], b["eeg"], b["subject"].long(), b["audio_pos"], b["audio_int"], b["has_mix"], eu, su


def add_unpaired_rows(mix, eeg, sub, tgt, oth, ok, eeg_u, sub_u, n_win):
    """Append one unpaired row per window (same mixture, unpaired EEG, label 0) to the attended rows; the unpaired rows have no separation target.
    ARGS
       mix, eeg, sub, tgt, oth, ok : attended rows, see make_pairs
       eeg_u, sub_u : unpaired EEG and its subject ids, tensors (B, T, 64) / (B,)
       n_win        : number of windows (= attended rows), int
    Returns
       (mix, eeg, sub, tgt, oth, ok) extended to 2 * n_win rows, and unp: bool tensor, True on the unpaired rows
    """
    n = len(mix)
    unp = torch.cat([torch.zeros(n, dtype=torch.bool, device=mix.device), torch.ones(n_win, dtype=torch.bool, device=mix.device)])
    cat = lambda a, b: torch.cat([a, b])
    return cat(mix, mix[:n_win]), cat(eeg, eeg_u[:n_win]), cat(sub, sub_u[:n_win]), cat(tgt, tgt[:n_win]), cat(oth, oth[:n_win]), cat(ok, ok[:n_win]), unp


def add_negative_rows(mix, eeg, sub, tgt, oth, ok, eeg_negs, sub_negs, kinds, n_win):
    """Append K negative rows per window (block k = the k-th negative type of every window): [attended | neg 1 | ... | neg K].
    ARGS
       mix, eeg, sub, tgt, oth, ok : attended rows, see make_pairs
       eeg_negs : negative EEG, tensor (B, K, T, 64)
       sub_negs : subject ids of the negatives, tensor (B, K)
       kinds    : negative type of each (index into Data.tse_dataset.NEG_KINDS), tensor (B, K)
       n_win    : number of windows (= attended rows), int
    Returns
       (mix, eeg, sub, tgt, oth, ok, unp, kind_rows); unp is True on the negative rows, kind_rows is -1 on the attended rows
    """
    n, K = len(mix), eeg_negs.size(1)
    unp = torch.cat([torch.zeros(n, dtype=torch.bool, device=mix.device), torch.ones(K * n_win, dtype=torch.bool, device=mix.device)])
    kind_rows = torch.cat([torch.full((n,), -1, dtype=torch.long, device=mix.device)] + [kinds[:n_win, k] for k in range(K)])
    rep = lambda x: torch.cat([x] + [x[:n_win]] * K)
    eeg_all = torch.cat([eeg] + [eeg_negs[:n_win, k] for k in range(K)])
    sub_all = torch.cat([sub] + [sub_negs[:n_win, k] for k in range(K)])
    return rep(mix), eeg_all, sub_all, rep(tgt), rep(oth), rep(ok), unp, kind_rows


def balanced_bce(logit, label):
    """Binary cross-entropy with logits where the positive and the negative rows weigh the same class-wise.
    ARGS
       logit : head logits, tensor (R,)
       label : 1 for paired, 0 for unpaired, float tensor (R,)
    Returns
       Weighted sum of the per-row losses, scalar tensor
    """
    l = F.binary_cross_entropy_with_logits(logit.float(), label, reduction="none")
    pos, neg = label > 0.5, label <= 0.5
    n_cls = int(pos.any()) + int(neg.any())
    wts = torch.zeros_like(l)
    if pos.any():
        wts[pos] = 1.0 / (n_cls * pos.sum())
    if neg.any():
        wts[neg] = 1.0 / (n_cls * neg.sum())
    return (l * wts).sum()


def adv_weight(t, ep, step, spe):
    """Weight of the adversarial term: adv_warm_w in the warm epochs, then a linear ramp to loss_w_adv.
    ARGS
       t    : train config (adv_warm_epochs, adv_warm_w, adv_ramp_steps, loss_w_adv), TSETrainCfg
       ep   : 0-based epoch index, int
       step : optimizer steps taken so far, int
       spe  : optimizer steps per epoch, int
    Returns
       Current weight, float
    """
    if ep < t.adv_warm_epochs:
        return t.adv_warm_w
    frac = 1.0 if t.adv_ramp_steps <= 0 else min(1.0, (step - t.adv_warm_epochs * spe) / t.adv_ramp_steps)
    return t.adv_warm_w + (t.loss_w_adv - t.adv_warm_w) * frac


def build_tse(cfg, enc, eeg_sr, audio_sr, dev):
    """Build the extractor of cfg.arch: TRACE = the TRACE model with the frozen EEG tower (and the audio tower of the pair head in the pair modes) of the contrastive checkpoint; neurospex / m3anet = the baselines.
    ARGS
       cfg      : TSE config, TSEConfig
       enc      : contrastive config of the checkpoint with this config's data overrides, Config
       eeg_sr   : EEG sampling rate (Hz), int
       audio_sr : audio sampling rate (Hz), int
       dev      : device, torch.device
    Returns
       The model on the device, TRACE or NeuroSpex
    """
    if cfg.arch == "neurospex":                                    # baseline: raw waveform in, no EEG tower / STFT
        from model.neurospex.neurospex import NeuroSpex
        n = cfg.neurospex
        return NeuroSpex(
            speech_encoder=dict(input_ch=1, output_ch=n.Nx, kernel_size=n.L, stride=n.L // 2, padding=n.L // 2),
            eeg_encoder=dict(input_ch=n.Ny, n_adcblocks=n.n_adcblocks, n_adcheads=n.n_adcheads, preconv_kernel_size=n.preconv_kernel_size,
                             dconv_kernel_size=n.dconv_kernel_size, dropout=n.eeg_dropout),
            speech_decoder=dict(input_ch=n.Nx, frame_len=n.L, frame_hop=n.L // 2),
            spk_ext=dict(eeg_ch=n.Ny, speech_ch=n.Nx, n_ca_blocks=n.n_ca_blocks, n_ca_heads=n.n_ca_heads, tcn_channels=n.tcn_channels,
                         tcn_kernel_size=n.tcn_kernel_size, n_tcn_depth=n.n_tcn_depth, n_tcn_repeats=n.n_tcn_repeats, dropout=n.dropout, causal=n.causal)).to(dev)
    if cfg.arch == "m3anet":                                       # baseline: raw waveform + EEG at the audio rate; every length of the model comes from the data (window = seg_s * audio_sr)
        import dataclasses
        from model.m3anet.m3anet_tse import M3ANetTSE
        return M3ANetTSE(n_audio=int(round(enc.data.seg_s * audio_sr)), audio_sr=audio_sr, **dataclasses.asdict(cfg.m3anet)).to(dev)
    assert cfg.arch == "TRACE", f"arch must be 'TRACE', 'neurospex' or 'm3anet', got {cfg.arch!r}"
    m = cfg.model
    tower, _ = load_eeg_tower(cfg.enc_ckpt, eeg_sr, dev)
    pair_mode = cfg.train.loss in PAIR_LOSSES
    atower = load_audio_tower(cfg.enc_ckpt, audio_sr, dev) if pair_mode else None     # the frozen contrastive audio tower of the pair head
    r = audio_sr / (m.wave_L // 2) / 50                            # encoder frames / s = audio_sr / (L / 2); the fusion brings them to the EEG's 50 fps
    assert r >= 1 and abs(r - round(r)) < 1e-9, f"audio_sr / (wave_L / 2) / 50 = {r} must be a whole number >= 1 (audio_sr {audio_sr}, wave_L {m.wave_L}); e.g. 8 kHz and wave_L 20 give 16"
    wave_ratio = int(round(r))
    model = TRACE(tower, d_eeg=enc.model.d, N=m.N, H=m.H, K=m.K, n_blocks=m.n_blocks, power=m.power, attn_heads=m.attn_heads, eeg_chunk_s=enc.tower_seg_s, pair_audio_tower=atower,
                  fusion=m.fusion, fuse_kernel=m.fuse_kernel, enable_lagband=m.enable_lagband, lag_past=m.lag_past, lag_future=m.lag_future, pair_gate=pair_mode, hard_gate_eval=m.eval_hard_gate,
                  pair_dropout=m.pair_dropout, pair_zfused=m.pair_zfused, pair_gate_detach=m.pair_gate_detach, eeg_mlp_hidden=m.eeg_mlp_hidden, mask_setup=m.mask_setup, mask_eps=m.mask_eps,
                  wave_Nx=m.wave_Nx, wave_L=m.wave_L, wave_ratio=wave_ratio,
                  fuse_kwargs=dict(d_h=m.tf_d_h, gru_hidden=m.tf_gru_hidden, eeg_dropout=m.tf_eeg_dropout, bottleneck=m.tf_bottleneck, expand=m.tf_expand, K=m.kernel_win_size, init=m.kernel_initialization) if m.fusion == "temporal_film" else None).to(dev)
    model.dprnn.grad_ckpt = bool(m.grad_ckpt)
    model.g_min = float(m.g_min)                                  # affine floor of the gate (pair modes)
    return model     # the paired / unpaired classifier exists only in that loss mode


def map_has_split(map_csv, name):
    """Check whether the trial map has rows of a split.
    ARGS
       map_csv : trial map, str
       name    : split name (train / val / test), str
    Returns
       True if any row has that split, bool
    """
    return any(r["split"] == name for r in csv.DictReader(open(map_csv)))


class ShardSampler(Sampler):
    """Evaluation sampler: rank r takes indices r, r + world, ... (no padding, so no window is counted twice)."""

    def __init__(self, n, rank, world):
        self.idx = range(rank, n, world)

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


def pair_density_figure(logits, title, split=""):
    """Plot the density of p(paired) = sigmoid(logit) per EEG mode, one panel per dataset (shared with eval_tse.py).
    ARGS
       logits : {dataset: {mode: pair logits}}, dict of ndarray
       title  : figure title, str
       split  : split name shown in the panel titles, str
    Returns
       The figure, matplotlib Figure
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(logits)
    fig, axs = plt.subplots(1, len(names), figsize=(7.6 * len(names), 4.2), squeeze=False)      # extra width: the legend sits to the right of each panel
    bins = np.linspace(0, 1, 61)                                  # 60 bins of 1/60
    for ax, n in zip(axs[0], names):
        for k, (m, lg) in enumerate(logits[n].items()):
            p = 1 / (1 + np.exp(-np.asarray(lg, dtype=np.float64)))
            c = f"C{k}"
            ax.hist(p, bins=bins, density=True, color=c, alpha=0.2, lw=0)
            ax.hist(p, bins=bins, density=True, histtype="step", color=c, lw=1.2, label=f"{m} (called paired {100 * float((p >= 0.5).mean()):.0f}%)")
        ax.axvline(0.5, c="gray", lw=0.6, ls="--")
        ax.set_xlabel("p(paired) = sigmoid(logit)", fontsize=11); ax.set_ylabel("density", fontsize=11); ax.set_title(f"{split} | {n}" if split else n, fontsize=12)
        ax.tick_params(labelsize=10)
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False)       # outside the axes: never covers the curves
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- fixed attention-map windows
def build_map_set(ds, n_win, seed, salt):
    """Pick ONE random trial of a split and n_win contiguous windows of it with a fixed interferer, built like a dataset item (same at every epoch).
    ARGS
       ds    : dataset of the split, TSEDataset
       n_win : number of contiguous non-overlapping windows, int
       seed  : picks the trial and the interferer, int
       salt  : decorrelates the sets of different splits / datasets, int
    Returns
       Dict with mix (n, N), eeg (n, T, 64), tgt (n, N), sub (n,) and an info string
    """
    seg = ds.seg_s
    ts = [k * seg for k in range(n_win)]
    rng = np.random.default_rng([seed, salt])
    ok = []
    for r in sorted({r for r, _ in ds.anchors}):
        if ds.m.usable_s[r] < n_win * seg:
            continue
        c = None
        for t in ts:
            cc = set(ds.interferer_candidates(r, t))
            c = cc if c is None else c & cc
        if c:
            ok.append((r, sorted(c)))
    assert ok, f"no {ds.split} trial has {n_win} contiguous windows and an interferer"
    row, cands = ok[int(rng.integers(len(ok)))]
    B = cands[int(rng.integers(len(cands)))]
    s, A = ds.m.subject[row], ds.m.stim[row]
    rowB = ds.row_of[(s, B)]
    mix, eeg, tgt = [], [], []
    for t in ts:
        wA, wB = ds._wav(row, t), ds._wav(rowB, t)
        rA, rB = float(np.sqrt((wA ** 2).mean()) + 1e-8), float(np.sqrt((wB ** 2).mean()) + 1e-8)
        nA, nB = (ds.audio_rms / rA, ds.audio_rms / rB) if ds.audio_rms else (1.0, 1.0)
        gA, gB = mix_gains(rA * nA, rB * nB, ds.stim_id[A], ds.stim_id[B], t, ds._snr(row), ds.seed)
        mix.append(torch.from_numpy(((gA * nA) * wA + (gB * nB) * wB).astype(np.float32)))
        tgt.append(torch.from_numpy(((gA * nA) * wA).astype(np.float32)))
        eeg.append(ds._eeg(row, t))
    return dict(mix=torch.stack(mix), eeg=torch.stack(eeg), tgt=torch.stack(tgt),
                sub=torch.full((n_win,), ds.sub_id[s], dtype=torch.long),
                info=f"{ds.split}: {s} | attended {A} | interferer {B} | {n_win} x {seg:g}s from t=0")


@torch.no_grad()
def neurospex_attention_figure(model, ms, dev, title):
    """Plot the cross-attention of every CA block of NeuroSpex on the fixed windows: one block-diagonal map per block (EEG frames = query, speech frames = key).
    ARGS
       model : NeuroSpex baseline, model.neurospex.NeuroSpex
       ms    : fixed windows from build_map_set, dict
       dev   : device, torch.device
       title : figure title, str
    Returns
       The figure, matplotlib Figure
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    est, attn = model(ms["mix"].to(dev), ms["eeg"].to(dev), ms["sub"].to(dev), return_attn=True)    # fp32
    attn = attn.float().cpu().numpy()                                    # (n, n_blocks, P, P)
    n, nb, P, _ = attn.shape
    sdr = si_sdr(est.float(), ms["tgt"].to(dev)).mean().item()
    fig, axs = plt.subplots(1, nb, figsize=(5.5 * nb, 5.4), squeeze=False)
    for i, ax in enumerate(axs[0]):
        big = np.zeros((n * P, n * P), dtype=np.float32)                 # off-diagonal blocks = 0
        for k in range(n):
            big[k * P:(k + 1) * P, k * P:(k + 1) * P] = attn[k, i]
        im = ax.imshow(big, cmap="viridis", aspect="auto", interpolation="nearest", vmin=0, vmax=float(np.percentile(attn[:, i], 99.5)))
        for k in range(1, n):
            ax.axhline(k * P - 0.5, color="k", lw=0.3)
            ax.axvline(k * P - 0.5, color="k", lw=0.3)
        ax.set_title(f"CA block {i + 1}"); ax.set_xlabel("speech frame (key), pooled"); ax.set_ylabel("EEG frame (query), pooled")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"{title}\nSI-SDR of these windows {sdr:.2f} dB", fontsize=9)
    fig.tight_layout()
    return fig


@torch.no_grad()
def attention_figure(model, ms, dev, title):
    """Plot the cross-attention of the fixed windows as one block-diagonal map (the single audio stream).
    ARGS
       model : TSE model, TRACE
       ms    : fixed windows from build_map_set, dict
       dev   : device, torch.device
       title : figure title, str
    Returns
       The figure, matplotlib Figure
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    est, attn = model(ms["mix"].to(dev), ms["eeg"].to(dev), ms["sub"].to(dev), return_attn=True)   # fp32
    attn = attn.float().cpu().numpy()                                    # (n, 1, T_aud, T_eeg) at the encoder's fast rate
    n, S, Ta, Te = attn.shape
    sdr = si_sdr(est.float(), ms["tgt"].to(dev)).mean().item()
    fig, axs = plt.subplots(1, S, figsize=(7 * S, 6.8), squeeze=False)
    axs = axs[0]
    for i, name in enumerate(("audio",)):
        big = np.zeros((n * Ta, n * Te), dtype=np.float32)                  # off-diagonal blocks = 0
        for k in range(n):
            big[k * Ta:(k + 1) * Ta, k * Te:(k + 1) * Te] = attn[k, i]
        im = axs[i].imshow(big, cmap="viridis", aspect="auto", interpolation="nearest", vmin=0, vmax=float(np.percentile(attn[:, i], 99.5)))   # scale from the diagonal blocks only
        for k in range(1, n):
            axs[i].axhline(k * Ta - 0.5, color="k", lw=0.3)
            axs[i].axvline(k * Te - 0.5, color="k", lw=0.3)
        axs[i].set_title(f"{name} stream"); axs[i].set_xlabel("EEG frame (key), 50 fps"); axs[i].set_ylabel("audio frame (query), encoder rate")
        fig.colorbar(im, ax=axs[i], fraction=0.046, pad=0.02)
    fig.suptitle(f"{title}\nSI-SDR of these windows {sdr:.2f} dB", fontsize=9)
    fig.tight_layout()
    return fig
