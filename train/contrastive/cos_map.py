"""
Cosine-similarity figure for validation, produced after every epoch.

Matrix figure: one row per subject (16 subjects). Each row holds that anchor's 5 positive pairs (left block) and
       5 negative pairs (right block); colour = cosine similarity of the pair, grey = that pair does not exist
       (e.g. fewer than 4 other subjects heard the stimulus). A model that has learned the task shows a bright left
       block and a dark right block.
         +ve : own EEG | 4 other subjects' EEG, all with the same attended audio at the same time
         -ve : Time_shift x2 (same EEG, audio shifted by delta) | Attn_Swap (same subject, EEG while listening to the
               interferer) | Subj_swap x2 (other subjects, EEG while listening to the interferer)
Distribution figure: +ve vs -ve pair similarity distributions over the whole validation set, one panel per construction.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIR_COLUMNS = ["own", "subj 2", "subj 3", "subj 4", "subj 5",
                "Time_shift\n(mean of K)", "Attn_Swap\n(mean of K)", "Subj_swap\n(mean of K)"]
N_POS = 5
N_SHIFTS = 8      # K: number of instances averaged into each Time_shift / Attn_Swap / Subj_swap cell

# (panel title, +ve column, -ve column) in the per-anchor `sims` dict
GROUPS = [("Time_shift", "time_shift +  eeg,att", "time_shift -  eeg,att shifted"),
          ("Attn_Swap", "time_shift +  eeg,att", "attn_swap -  eeg(B),att"),
          ("AAD (attended vs interferer audio)", "time_shift +  eeg,att", "AAD   eeg,interferer"),
          ("Subject_invariance (sub_inv: EEG vs EEG)", "sub_inv +  eeg,eeg(s')", "sub_inv -  eeg,eeg(s' on B)")]


def render_cos_matrix(pair_matrix, subjects=None, title=""):
    """Draw the pair-similarity matrix (one row per subject, one column per pair type).
    ARGS
       pair_matrix : cosine similarities, NaN where a pair is absent, ndarray (n_subjects, 8)
       subjects    : row labels, list or None
       title       : figure title, str
    Returns
       The figure, matplotlib Figure
    """
    M = pair_matrix
    fig, ax = plt.subplots(figsize=(8, 7.5))
    lim = max(0.05, float(np.nanpercentile(np.abs(M), 99.5)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.85")
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", interpolation="nearest", cmap=cmap, vmin=-lim, vmax=lim)
    ax.axvline(N_POS - 0.5, color="k", lw=1.5)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(PAIR_COLUMNS, rotation=60, ha="left", fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([str(x) for x in subjects] if subjects is not None else range(M.shape[0]), fontsize=8)
    ax.set_ylabel("EEG representation (subject)")
    ax.text(N_POS / 2 - 0.5, M.shape[0] + 0.1, "+ve pairs", ha="center", va="top", fontsize=9, color="tab:blue")
    ax.text(N_POS + (M.shape[1] - N_POS) / 2 - 0.5, M.shape[0] + 0.1, "-ve pairs", ha="center", va="top", fontsize=9, color="tab:red")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("cosine similarity", labelpad=4)
    fig.suptitle(title, y=0.995, fontsize=11)
    return fig


def render_cos_dists(sims, title=""):
    """Draw the +ve / -ve cosine histograms of every pair construction.
    ARGS
       sims  : {pair column: similarities per anchor, NaN where absent}, dict of ndarray (N,)
       title : figure title, str
    Returns
       The figure, matplotlib Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.subplots_adjust(hspace=0.38, wspace=0.3)
    for a in axes.ravel()[len(GROUPS):]:
        a.axis("off")                                           # unused panel
    for a, (ttl, pos, neg) in zip(axes.ravel(), GROUPS):
        vp, vn = sims[pos][np.isfinite(sims[pos])], sims[neg][np.isfinite(sims[neg])]
        allv = np.concatenate([vp, vn])
        bins = np.linspace(allv.min(), allv.max(), 60) if allv.size else 10
        a.hist(vp, bins=bins, alpha=0.55, color="tab:blue", density=True, label="+ve pairs")
        a.hist(vn, bins=bins, alpha=0.55, color="tab:red", density=True, label="-ve pairs")
        a.set_title(ttl, fontsize=10)
        a.legend(fontsize=8, loc="upper left")
        a.tick_params(labelsize=7)
        a.set_xlabel("cosine similarity", fontsize=8)
        a.set_ylabel("density", fontsize=8)
    fig.suptitle(title, y=0.995, fontsize=11)
    return fig


def render_subject_map(S, labels, title="", note="", axis="subject (EEG windows, set %s)", cbar="mean cosine of pooled EEG embeddings", clip_diag=False, ticks=True):
    """Draw an N x N subject similarity heat map (a bright diagonal = a subject's windows are closer to each other than to others').
    ARGS
       S         : mean cosine between subject i's (rows) and subject j's (columns) pooled embeddings, ndarray (N, N)
       labels    : subject labels, list of str
       title, note : figure title and second line, str
       axis      : axis label, optionally with a %s for the A / B side, str
       cbar      : colour-bar label, str
       clip_diag : exclude the diagonal from the colour scale, bool
       ticks     : show subject labels, bool
    Returns
       The figure, matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    off = S[~np.eye(len(S), dtype=bool)]
    vmax = float(np.nanpercentile(off, 99.5)) if clip_diag else float(np.nanmax(S))       # clip_diag: the diagonal (=1) must not set the scale
    im = ax.imshow(S, cmap="viridis", interpolation="nearest", vmin=float(np.nanpercentile(off, 1)), vmax=vmax)
    step = max(1, len(S) // 32)
    if ticks:
        ax.set_xticks(range(0, len(S), step)); ax.set_xticklabels(labels[::step], rotation=90, fontsize=6)
        ax.set_yticks(range(0, len(S), step)); ax.set_yticklabels(labels[::step], fontsize=6)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(axis % "B" if "%s" in axis else axis); ax.set_ylabel(axis % "A" if "%s" in axis else axis)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(cbar)
    fig.suptitle(title + ("\n" + note if note else ""), fontsize=10)
    return fig


def render_subject_report(S, ks, acc_k, chance, shuf_mean=None, shuf_std=None, title="", note="", seg_s=5.0):
    """Draw the split-half subject map (left) and subject accuracy vs windows averaged per query (right).
    ARGS
       S         : cosine of subject i's half-0 mean (rows) vs subject j's half-1 mean (columns), ndarray (N, N)
       ks        : numbers of windows averaged per query, list of int
       acc_k     : subject accuracy for each k, list of float
       chance    : 1 / N, float
       shuf_mean, shuf_std : accuracy with shuffled labels, float or None
       title, note : figure title and note, str
       seg_s     : window length (s), float
    Returns
       The figure, matplotlib Figure
    """
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    im = ax.imshow(S, cmap="viridis", interpolation="nearest", vmin=float(np.nanpercentile(S, 1)), vmax=float(np.nanpercentile(S, 99.5)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("Subjects (half 1: later windows)"); ax.set_ylabel("Subjects (half 0: earlier windows)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("Cosine of two halves of averaged windows", fontsize=11)
    xs = [k * seg_s for k in ks]                              # window length in seconds
    ax2.plot(xs, acc_k, "-o", color="C3", label="nearest-subject accuracy")
    ax2.axhline(chance, color="gray", ls="--", label=f"chance 1/N = {chance:.3f}")
    if shuf_mean is not None:
        ax2.axhline(shuf_mean, color="gray", ls=":", label=f"shuffled labels {shuf_mean:.3f}" + (f" +- {shuf_std:.3f}" if shuf_std is not None else ""))
    ax2.set_xscale("log"); ax2.set_ylim(0, 1.0); ax2.set_box_aspect(1)       # square, same size as the heatmap
    tk = [x for i, x in enumerate(xs) if i == len(xs) - 1 or xs[i + 1] / x > 1.4]      # drop ticks that would overlap
    ax2.set_xticks(tk); ax2.set_xticklabels([f"{x:g}" for x in tk]); ax2.minorticks_off()
    ax2.set_xlabel("EEG averaged per query (s)"); ax2.set_ylabel("subject classification accuracy"); ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)
    fig.align_xlabels([ax, ax2])                              # both x labels at the same height
    fig.subplots_adjust(wspace=0.42, top=0.84)                # room for the colour-bar label and the title
    fig.suptitle(title + ("\n" + note if note else ""), fontsize=9)
    return fig


def render_clusters(xy, label_sets, title=""):
    """Draw a 2-D embedding layout, one panel per label set, points coloured by label.
    ARGS
       xy         : 2-D layout of pooled EEG embeddings, ndarray (N, 2)
       label_sets : {panel name: N short labels}, dict of list of str
       title      : figure title, str
    Returns
       The figure, matplotlib Figure
    """
    n = len(label_sets)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7.2), squeeze=False)
    pad = 0.05 * (xy.max(0) - xy.min(0))
    lo, hi = xy.min(0) - pad, xy.max(0) + pad
    for ax, (name, labs) in zip(axes[0], label_sets.items()):
        labs = np.array(labs)
        uniq = sorted(set(labs))
        if len(uniq) <= 10:                                   # few classes: distinct, clearly visible colours (gist_ncar ends in near-white)
            cols = plt.get_cmap("tab10")(np.arange(len(uniq)))
        else:
            cols = plt.get_cmap("gist_ncar")(0.03 + 0.9 * np.random.default_rng(0).permutation(len(uniq)) / max(len(uniq) - 1, 1))
        c = cols[np.searchsorted(uniq, labs)]
        ax.scatter(xy[:, 0], xy[:, 1], color=c, s=16, linewidths=0 if len(uniq) > 10 else 0.3, edgecolors="none" if len(uniq) > 10 else "k")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_box_aspect(1)                                  # square panel
        ax.grid(True, color="0.8", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{name} ({len(uniq)} labels)", fontsize=10)
    fig.suptitle(title, fontsize=11)
    return fig
