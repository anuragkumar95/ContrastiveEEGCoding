"""
EEG-embedding plot for a few fixed validation signals.

Per signal (column):
  top   : EEG embedding (embedding dimension x time) from the EEG tower
  middle: the same embedding minus the mean of the plotted signals, i.e. the part specific to that signal
          (the shared part is mostly the encoder's fixed positional encoding)
  bottom: frame-wise cosine between the EEG embedding and the attended / interferer audio embedding over time
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


def render_eeg_embeddings(items, fps=50, title=""):
    """items: list of dicts with eeg_emb (T,d), cos_att (T,), cos_int (T,), label (str)."""
    n = len(items)
    rows = 3
    fig, axes = plt.subplots(rows, n, figsize=(5.2 * n, 3.5 * rows + 0.5),
                             gridspec_kw=dict(height_ratios=[1.4, 1.4, 1], hspace=0.42, wspace=0.28), squeeze=False)
    lim = max(float(np.percentile(np.abs(it["eeg_emb"]), 99)) for it in items)
    mean_emb = np.mean([it["eeg_emb"] for it in items], 0)
    dlim = max(0.05, max(float(np.percentile(np.abs(it["eeg_emb"] - mean_emb), 99)) for it in items))
    for j, it in enumerate(items):
        E = it["eeg_emb"]
        T = E.shape[0]
        ax = axes[0, j]
        im = ax.imshow(E.T, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       extent=[0, T / fps, E.shape[1], 0])
        ax.set_title(it["label"], fontsize=9)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("embedding dimension" if j == 0 else "", fontsize=8)
        ax.tick_params(labelsize=7)
        ax2 = axes[1, j]
        im2 = ax2.imshow((E - mean_emb).T, aspect="auto", interpolation="nearest", cmap="PuOr_r", vmin=-dlim, vmax=dlim,
                         extent=[0, T / fps, E.shape[1], 0])
        ax2.set_xlabel("time (s)", fontsize=8)
        ax2.set_ylabel("minus mean of the signals" if j == 0 else "", fontsize=8)
        ax2.tick_params(labelsize=7)
        t = np.arange(len(it["cos_att"])) / fps
        b = axes[2, j]
        for c, colr, name in ((it["cos_att"], "tab:blue", "attended audio"), (it["cos_int"], "tab:red", "interferer audio")):
            b.plot(t, c, color=colr, alpha=0.18, lw=0.6)
            b.plot(t, _smooth(c, fps), color=colr, lw=1.6, label=f"{name}  mean {c.mean():+.3f}")
        b.axhline(0, color="k", lw=0.5)
        b.set_xlabel("time (s)", fontsize=8)
        b.set_ylabel("frame cosine (1 s smoothing)" if j == 0 else "", fontsize=8)
        b.legend(fontsize=7, loc="upper right")
        b.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes[0, :], fraction=0.02, pad=0.015, label="embedding value")
    fig.colorbar(im2, ax=axes[1, :], fraction=0.02, pad=0.015, label="deviation from mean")
    fig.suptitle(title, y=0.995, fontsize=11)
    return fig
