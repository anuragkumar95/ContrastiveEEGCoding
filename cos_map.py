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
GROUPS = [("Time_shift", "C1 +  eeg,att", "C1 -  eeg,att shifted"),
          ("Attn_Swap", "C1 +  eeg,att", "C2 -  eeg(B),att"),
          ("AAD (attended vs interferer audio)", "C1 +  eeg,att", "AAD   eeg,interferer"),
          ("Subject_invariance (C4: EEG vs EEG)", "C4 +  eeg,eeg(s')", "C4 -  eeg,eeg(s' on B)")]


def render_cos_matrix(pair_matrix, subjects=None, title=""):
    """pair_matrix: (n_subjects, 8) -> Figure. One row per subject (EEG representation); columns = pair types, each pairing
    that EEG with the anchor's attended-audio representation (Time_shift: audio shifted, averaged over K shifts)."""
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
    """sims: {pair column: (N,) array, NaN where absent} -> Figure of the +ve/-ve cosine histograms only."""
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
    """S: (N, N) mean cosine between pooled EEG embeddings of subject i's windows (rows) and subject j's windows (columns),
    different windows only. A bright diagonal = windows of one subject are closer to each other than to other subjects'."""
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


def render_subject_report(S, ks, acc_k, chance, shuf_mean, shuf_std, title="", note=""):
    """Left: N x N cosine between the mean embedding of subject i's half 0 (rows) and subject j's half 1 (columns), no tick labels;
    a strong diagonal with a weak off-diagonal = subject information. Right: subject classification accuracy against the number
    of windows averaged in the query, with chance 1/N and the shuffled-label level."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    im = ax.imshow(S, cmap="viridis", interpolation="nearest", vmin=float(np.nanpercentile(S, 1)), vmax=float(np.nanpercentile(S, 99.5)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("subject B (mean of half 1 of its windows)"); ax.set_ylabel("subject A (mean of half 0 of its windows)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("cosine of mean pooled EEG embeddings")
    ax2.plot(ks, acc_k, "-o", color="C3", label="nearest-subject accuracy")
    ax2.axhline(chance, color="gray", ls="--", label=f"chance 1/N = {chance:.3f}")
    ax2.fill_between([min(ks), max(ks)], shuf_mean - 2 * shuf_std, shuf_mean + 2 * shuf_std, color="gray", alpha=0.25, label="shuffled labels (+-2 sd)")
    ax2.set_xscale("log"); ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("windows averaged in the query"); ax2.set_ylabel("subject classification accuracy"); ax2.grid(alpha=0.3)
    ax2.legend(loc="center right", fontsize=8)
    fig.suptitle(title + ("\n" + note if note else ""), fontsize=10)
    fig.subplots_adjust(wspace=0.45)                          # room for the colour-bar label between the two panels
    return fig


def render_clusters(xy, label_sets, title=""):
    """xy: (N, 2) 2-D layout of pooled EEG embeddings; label_sets: {panel name: list of N short strings}. One square panel per
    label set with gridlines; points are coloured by label (no legend, no text on the points)."""
    n = len(label_sets)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7.2), squeeze=False)
    pad = 0.05 * (xy.max(0) - xy.min(0))
    lo, hi = xy.min(0) - pad, xy.max(0) + pad
    for ax, (name, labs) in zip(axes[0], label_sets.items()):
        labs = np.array(labs)
        uniq = sorted(set(labs))
        cols = plt.get_cmap("gist_ncar")(np.random.default_rng(0).permutation(len(uniq)) / max(len(uniq) - 1, 1))
        c = cols[np.searchsorted(uniq, labs)]
        ax.scatter(xy[:, 0], xy[:, 1], color=c, s=16, linewidths=0)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_box_aspect(1)                                  # square panel
        ax.grid(True, color="0.8", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{name} ({len(uniq)} labels)", fontsize=10)
    fig.suptitle(title, fontsize=11)
    return fig
