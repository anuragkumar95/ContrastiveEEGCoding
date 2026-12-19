"""
Evaluate a trained TSE checkpoint (arch TRACE, or the neurospex baseline: see eval/tse/neurospex) window by window, with EEG controls, and scatter-plot sisdr_int against sisdr_att.

Every window of the val / test split (per dataset) is run through the model once per EEG MODE, on the SAME mixture:
  real      the real, paired (attended) EEG
  zeros     an all-zero EEG window                                           (= the channel mean after normalisation)
  noise     i.i.d. Gaussian noise, std --noise_std (1 = the scale of the normalised EEG)
  unpaired_shift  the SAME recording (same subject, same trial) at a different time stamp: the window start is moved by 10-15 s (--shift_min / --shift_max), earlier or later, seeded
  unpaired_trial  the SAME time stamp from a completely different recording: a trial id that differs from the window's own and from its swapped (interferer) trial, any subject, same split (val windows: val
            donors, test: test), with the donor's own subject id. If the split holds no such trial of the evaluated dataset (the mixed KUL splits: only the trial and its swapped trial), the donor is a SparrKULee
            recording of the same split
  swap      (optional) the same subject's EEG while listening to the INTERFERER (the swap augmentation pair)
and for each: sisdr_att = SI-SDR(output, attended source), sisdr_int = SI-SDR(output, interferer).
A model that uses the EEG should drop to chance (decision accuracy ~50%, att ~ int) on zeros / noise / unpaired_shift / unpaired_trial, and flip on swap.

Paired / unpaired CLASSIFIER (checkpoints trained with train.loss = sisdr+pair_ce or sisdr+pair_adv; a binary head on the coupling between the EEG and the MIXTURE, logit = a c + b): its logit is recorded for every window and mode. The correct decision is "paired" for real and
swap, "unpaired" for zeros, noise, unpaired_shift and unpaired_trial. The mask gate is recorded too: per window the gate that was applied (hard: 0 / 1 as chosen by --gate, soft: p), and per mode the share of open gates, the SI-SDRs of the windows
with an open and with a closed gate, and -- unless --no_open_ref -- the same windows with the gate forced open ("ungated"), so you see what the gate costs or buys (table
"mask gate", summary.json "gate" per mode, CSV columns gate / sisdr_att_open / sisdr_int_open).
Per mode: pair_acc (share of windows classified correctly, threshold p = 0.5), mean p, share called paired; for every
unpaired-type mode also the AUROC of the logit separating real from that mode (same mixtures). In the console table, summary.json ("pair" per mode), windows_<split>.csv
(pair_logit) and pair_p_<split>.png (histograms of p per mode).
Figures (per split): scatter_<split>.png (real EEG: x = sisdr_att, y = sisdr_int, one panel per dataset; below y = x = closer to the attended
talker) and scatter_<split>_controls.png (rows = datasets, columns = modes).

  python eval/tse/trace/eval_tse.py --ckpt runs/tse_sisdr/best.pt [--splits val test] [--modes real zeros noise unpaired_shift unpaired_trial] [--out_dir DIR] [section.key=value ...]

Settings (data.ds, data.seg_s, ...) come from the checkpoint's config; override with section.key=value, e.g. data.ds=sparr. The hop between the evaluated windows is
--hop_s (default 5 s = non-overlapping windows for the 5 s window length), whatever hop the model was trained with. Writes <out_dir>/scatter_<split>[_controls].png, pair_p_<split>.png, windows_<split>.csv (one row per window and mode)
and summary.json. Default modes: real zeros noise unpaired_shift unpaired_trial, the 5 scatter panels (with or without a pair head).
"""
import argparse
import csv
import json
import os
import sys
import warnings

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")      # no HF Hub / transformers notices (unauthenticated-request warning, wav2vec2 LOAD REPORT, weight-loading bar); real errors still print
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")                             # Python warnings (library deprecations etc.) are not printed

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "train", "tse"), os.path.join(ROOT, "train", "contrastive")]   # repo root (Data, model), tse_utils / tse_config, config

try:                                                          # the transformers logger is configured once it is imported
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except ImportError:
    pass
from tse_utils import PAIR_LOSSES, build_tse, map_has_split, pair_density_figure, si_sdr, to_dev
from tse_config import TSEConfig

ALL_MODES = ("real", "zeros", "noise", "unpaired_shift", "unpaired_trial", "swap")
BLUE, ORANGE = "blue", "orange"            # scatter / histogram colours: output closer to the attended source (att > int) / to the interferer (int > att)
PAIRED_MODES = ("real", "swap")                     # the EEG goes with the mixture: the classifier should say paired
MODE_LABEL = {"real": "Paired EEG", "zeros": "Zero EEG", "noise": "Gaussian-noise EEG", "swap": "Swap (EEG of the interferer)",       # figure labels only; summary.json / csv keep the mode names
              "unpaired_shift": "Unpaired (time-shift)", "unpaired_trial": "Unpaired (other trial)"}
UNPAIRED_MODES = ("zeros", "noise", "unpaired_shift", "unpaired_trial")      # it does not: the classifier should say unpaired


# ------------------------------------------------------------------------------------------------------------ data
class WithUnpaired(Dataset):
    """Adds the two real-EEG unpaired inputs to every item, both drawn once per window (seeded):
       eeg_shift / subject_shift : the SAME recording (subject, trial) at a start moved by a uniform 10-15 s (shift_range), earlier or later, inside the usable EEG.
       eeg_trial / subject_trial : the SAME start time from a different recording of the same split: trial id != the window's own and != its swapped trial (the trial of the interferer), any subject
                                   (the donor's own subject id goes with its EEG). Donors of the evaluated dataset first; if the split has none (mixed KUL splits: only the trial and its swapped
                                   trial), the SparrKULee recordings of the same split."""

    def __init__(self, ds, seed=0, shift_range=(10.0, 15.0)):
        self.ds, self.seed, self.shift_range = ds, seed, tuple(shift_range)
        m = ds.m
        self.tid = m.trial.astype(str).to_numpy()
        self.dset, self.subj, self.stim, self.part, self.use = (m[c].to_numpy() for c in ("dataset", "subject", "stim", "partner", "usable_s"))
        self.rows = np.array([r for r, _ in ds.anchors])
        self.starts = np.array([ds._start(r, sl) for r, sl in ds.anchors])
        pool = ds._donor_rows                                             # the recordings of this split (any dataset)
        rng = np.random.default_rng(seed)
        self.tr_row, self.sh_start = np.zeros(len(self.rows), int), np.zeros(len(self.rows))
        for i, (r, t) in enumerate(zip(self.rows, self.starts)):
            self.sh_start[i] = self._shifted_start(rng, r, t)
            self.tr_row[i] = self._trial_donor(rng, pool, r, t)

    def _shifted_start(self, rng, r, t):
        lo, hi = self.shift_range
        top = self.use[r] - self.ds.seg_s                                 # last valid start of this recording
        for _ in range(100):
            d = rng.uniform(lo, hi) * (1 if rng.random() < 0.5 else -1)
            if 0.0 <= t + d <= top:
                return float(t + d)
        raise RuntimeError(f"no time-shifted window ({lo:g}-{hi:g} s) for recording {r} at t = {t:.2f} s (usable {self.use[r]:.1f} s)")

    def _trial_donor(self, rng, pool, r, t):
        excl = {self.tid[r]}
        rb = self.ds.row_of.get((self.subj[r], self.part[r])) if self.part[r] else None              # the swapped (interferer) trial of the same subject
        if rb is not None:
            excl.add(self.tid[rb])
        ok = (self.use[pool] >= t + self.ds.seg_s) & ~np.isin(self.tid[pool], list(excl))
        cand = pool[ok & (self.dset[pool] == self.dset[r])]
        if len(cand) == 0:                                                # no other trial of this dataset in the split: the SparrKULee recordings of the split
            cand = pool[ok & (self.dset[pool] == "sparr")]
        assert len(cand), f"no unpaired (other-trial) EEG for recording {r} at t = {t:.2f} s"
        return int(cand[int(rng.integers(len(cand)))])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        r, rs = self.rows[i], int(self.tr_row[i])
        item["eeg_shift"], item["subject_shift"] = self.ds._eeg(r, float(self.sh_start[i])), self.ds.sub_id[self.subj[r]]
        item["eeg_trial"], item["subject_trial"] = self.ds._eeg(rs, float(self.starts[i])), self.ds.sub_id[self.subj[rs]]          # val / test: no jitter, no perturbation
        return item


# ------------------------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_windows(model, loader, dev, amp_dtype, use_amp, max_batches, modes, noise_std, seed, desc="", open_ref=False):
    """-> {mode: {sisdr_att, sisdr_int, sisdr_mix, subject, t_start, row [, pair_logit, gate [, sisdr_att_open, sisdr_int_open]]: per-window arrays}}. The bracketed keys exist only
    for a model with the paired / unpaired classifier: pair_logit, gate = the mask gate that was applied (hard: 0 / 1, soft: p), and with open_ref the SI-SDRs of the SAME windows
    with the gate forced open (the separator without the gate)."""
    model.eval()
    pair_on = bool(getattr(model, "pair_gate", False))
    open_ref = open_ref and pair_on
    keys = ("sisdr_att", "sisdr_int", "sisdr_mix", "subject", "t_start", "row") + (("pair_logit", "gate") if pair_on else ()) + (("sisdr_att_open", "sisdr_int_open") if open_ref else ())
    out = {m: {k: [] for k in keys} for m in modes}
    gen = torch.Generator(device=dev).manual_seed(seed)
    total = min(len(loader), max_batches) if max_batches else len(loader)
    pbar = tqdm(total=total, desc=desc, unit="batch", dynamic_ncols=True)
    n, wins = 0, {m: 0 for m in modes}
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        pbar.update(1)
        b = to_dev(b, dev)
        ok = b["has_mix"]
        if not ok.any():
            continue
        mix, tgt, itf = b["mixture"][ok], b["audio_pos"][ok], b["audio_int"][ok]
        eeg, sub = b["eeg"][ok], b["subject"][ok].long()
        inputs = {"real": (eeg, sub), "zeros": (torch.zeros_like(eeg), sub),
                  "noise": (noise_std * torch.randn(eeg.shape, device=dev, generator=gen), sub)}
        if "unpaired_shift" in modes:
            inputs["unpaired_shift"] = (b["eeg_shift"][ok], b["subject_shift"][ok].long())
        if "unpaired_trial" in modes:
            inputs["unpaired_trial"] = (b["eeg_trial"][ok], b["subject_trial"][ok].long())
        if "swap" in modes:
            inputs["swap"] = (b["eeg_swap"][ok], sub)
        for m in modes:
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                o = model(mix, *inputs[m], return_pair=pair_on)
            est, pl = (o[0].float(), o[1]) if pair_on else (o.float(), None)
            if pair_on:
                out[m]["pair_logit"].append(pl.float().cpu())
                pg = torch.sigmoid(pl.float() / getattr(model, "gate_tau", 1.0))      # same temperature as TRACE.gate
                out[m]["gate"].append(((pg >= getattr(model, "gate_threshold", 0.5)).float() if getattr(model, "hard_gate_eval", False) else model.clamp_gate(pg) if getattr(model, "gate_lo", None) is not None else pg).cpu())    # the gate that was applied to the masks
            if open_ref:                                          # the same windows with the gate forced open: what the separator does without the gate
                model.force_gate = 1.0
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    est_o = model(mix, *inputs[m]).float()
                model.force_gate = None
                out[m]["sisdr_att_open"].append(si_sdr(est_o, tgt).float().cpu()); out[m]["sisdr_int_open"].append(si_sdr(est_o, itf).float().cpu())
            att, itf_s = si_sdr(est, tgt), si_sdr(est, itf)
            for k, v in (("sisdr_att", att), ("sisdr_int", itf_s), ("sisdr_mix", si_sdr(mix, tgt)),
                         ("subject", b["subject"][ok]), ("t_start", b["t_start"][ok]), ("row", b["row"][ok])):
                out[m][k].append(v.float().cpu())
            wins[m] += int((att > itf_s).sum())
        n += int(ok.sum())
        pbar.set_postfix_str(f"{n} windows | att>int " + " ".join(f"{m} {100 * wins[m] / n:.0f}%" for m in modes))
    pbar.close()
    return {m: {k: torch.cat(v).numpy() if v else np.zeros(0) for k, v in d.items()} for m, d in out.items()}


def _mean(x):
    return float(x.mean()) if len(x) else float("nan")


def summarise(r):
    """decision_acc = share of windows whose output is closer to the attended source (sisdr_att > sisdr_int). correct = those windows: mean
    sisdr_att (the winner) and sisdr_int; wrong = windows with int > att: mean sisdr_int (the winner) and sisdr_att."""
    att, itf = r["sisdr_att"], r["sisdr_int"]
    ok = att > itf
    return {"n": int(len(att)), "decision_acc": float(ok.mean()), "sisdr_att": float(att.mean()), "sisdr_int": float(itf.mean()),
            "att_minus_int": float((att - itf).mean()), "sisdr_mix": float(r["sisdr_mix"].mean()), "sisdri": float((att - r["sisdr_mix"]).mean()),
            "correct": {"n": int(ok.sum()), "mean_sisdr_att": _mean(att[ok]), "mean_sisdr_int": _mean(itf[ok])},
            "wrong": {"n": int((~ok).sum()), "mean_sisdr_int": _mean(itf[~ok]), "mean_sisdr_att": _mean(att[~ok])}}


def pair_summary(res_mode, mode, real_logit=None):
    """Classifier statistics of one EEG mode from its per-window logits: pair_acc = share classified correctly (paired expected for real / swap, unpaired for
    zeros / noise / unpaired_shift / unpaired_trial; threshold p = 0.5), p_mean, frac_called_paired, and for the unpaired-type modes auroc_vs_real = P(logit_real > logit_mode)
    over the same windows (ties count 1/2)."""
    lg = res_mode["pair_logit"]
    paired_expected = mode in PAIRED_MODES
    out = {"pair_acc": float(((lg >= 0) == paired_expected).mean()), "p_mean": float((1 / (1 + np.exp(-lg))).mean()), "frac_called_paired": float((lg >= 0).mean())}
    if real_logit is not None and mode in UNPAIRED_MODES:
        rng = np.random.default_rng(0)                                        # subsample so the pairwise comparison stays small
        a = real_logit[rng.permutation(len(real_logit))[:4000]]
        b = lg[rng.permutation(len(lg))[:4000]]
        out["auroc_vs_real"] = float(((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()))
    return out


def gate_summary(r, thr=0.5):
    """What the mask gate did, per EEG mode (needs the classifier). open_frac = share of windows with the gate open (g >= thr); open / closed = SI-SDRs of the windows in each gate
    state (a closed gate gives exactly the mixture, so ~ sisdr_mix for both sources); ungated = the same windows with the gate forced open (the separator without the gate), so
    the cost / benefit of the gate is gated vs ungated."""
    g, att, itf = r["gate"], r["sisdr_att"], r["sisdr_int"]
    opn = g >= thr

    def block(mask, a, i):
        return {"n": int(mask.sum()), "sisdr_att": _mean(a[mask]), "sisdr_int": _mean(i[mask]),
                "decision_acc": float((a[mask] > i[mask]).mean()) if mask.any() else float("nan")}
    out = {"gate_mean": float(g.mean()), "open_frac": float(opn.mean()), "gated": block(np.ones_like(opn), att, itf), "open": block(opn, att, itf), "closed": block(~opn, att, itf)}
    if "sisdr_att_open" in r:
        out["ungated"] = block(np.ones_like(opn), r["sisdr_att_open"], r["sisdr_int_open"])
    return out


def pair_hist_figure(res, split, modes, title):
    """Density of p = sigmoid(logit) per EEG mode, one panel per dataset (the figure is shared with train_tse.py's per-epoch wandb plot)."""
    return pair_density_figure({n: {MODE_LABEL.get(m, m): res[n][m]["pair_logit"] for m in modes} for n in res}, title, split)


# ------------------------------------------------------------------------------------------------------------ plots
def draw_panel(ax, r, title, fs=10, hist_top=False):
    """One scatter: x = sisdr_att, y = sisdr_int. Stats box (legend) in the lower left. hist_top: a histogram of the x values (sisdr_att of every window, as a density) is
    drawn directly above the scatter, on the same x axis, as one single distribution (not split by att > int / int > att);
    the title then goes above the histogram."""
    s = summarise(r)
    att, itf = r["sisdr_att"], r["sisdr_int"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(att), size=min(len(att), 20000), replace=False)                 # statistics use every window; only the drawing is capped
    lo, hi = float(np.percentile(np.r_[att, itf], 0.5)) - 1, float(np.percentile(np.r_[att, itf], 99.5)) + 1
    ax.scatter(att[idx], itf[idx], s=5, alpha=0.1, c=np.where(att[idx] > itf[idx], BLUE, ORANGE), edgecolors="black", linewidths=0.4)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.axhline(0, c="gray", lw=0.4); ax.axvline(0, c="gray", lw=0.4)
    ax.grid(True, color="#4d4d4d", lw=0.7, alpha=0.8); ax.set_axisbelow(True)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("sisdr_att  (output vs attended, dB)", fontsize=fs); ax.set_ylabel("sisdr_int  (output vs interferer, dB)", fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    title_ax = ax
    if hist_top:                                                                           # density of the points along x, aligned with the scatter's x axis
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        ax_h = make_axes_locatable(ax).append_axes("top", size="36%", pad=0.08, sharex=ax)
        bins = np.linspace(lo, hi, 21)                                                     # every window, not the drawn subsample; ONE distribution (no blue/orange split)
        ax_h.hist(att, bins=bins, density=True, color="gray", alpha=0.8)
        ax_h.axvline(0, c="gray", lw=0.4)
        ax_h.tick_params(labelbottom=False, labelsize=fs - 1)
        ax_h.set_ylabel("density", fontsize=fs)
        title_ax = ax_h
    title_ax.set_title(f"{title}\n{s['n']} windows | decision accuracy {100 * s['decision_acc']:.1f}%", fontsize=fs + 1)
    c, w = s["correct"], s["wrong"]
    ax.text(0.03, 0.03, f"mean att {s['sisdr_att']:.2f}, int {s['sisdr_int']:.2f} (mix {s['sisdr_mix']:.2f})\n"
                        f"att>int {100 * c['n'] / s['n']:.0f}%: att {c['mean_sisdr_att']:.2f}, int {c['mean_sisdr_int']:.2f}\n"
                        f"int>att {100 * w['n'] / s['n']:.0f}%: int {w['mean_sisdr_int']:.2f}, att {w['mean_sisdr_att']:.2f}",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=fs - 1.5, bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    ax.text(0.97, 0.97, "below y=x: attended\nabove y=x: interferer", transform=ax.transAxes, ha="right", va="top",
            fontsize=fs - 1.5, color="#444444")


def scatter_figure(res, split, title):
    """Real EEG: one panel per dataset. res = {dataset: {mode: arrays}}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    fig, axs = plt.subplots(1, len(names), figsize=(5.4 * len(names), 5.6), squeeze=False)
    for ax, n in zip(axs[0], names):
        draw_panel(ax, res[n]["real"], f"{split} | {n} | real EEG", fs=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def controls_figure(res, split, modes, title):
    """Rows = datasets, columns = EEG modes; above every scatter a histogram (density) of its x values (sisdr_att)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    fig, axs = plt.subplots(len(names), len(modes), figsize=(4.2 * len(modes), 5.8 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        for j, m in enumerate(modes):
            draw_panel(axs[i, j], res[n][m], f"{split} | {n} | {MODE_LABEL.get(m, m)}", fs=9, hist_top=True)       # a density histogram of sisdr_att above every scatter
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88 if len(names) == 1 else 0.93, bottom=0.11 if len(names) == 1 else 0.06, wspace=0.42, hspace=0.62)   # tight_layout ignores the appended axes
    return fig


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="TSE checkpoint (best.pt / last.pt / epoch_###.pt of train_tse.py)")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test", "train"])
    ap.add_argument("--modes", nargs="+", default=None, choices=list(ALL_MODES),
                    help="EEG inputs to evaluate on the same mixtures (real is always included). Default: real zeros noise unpaired_shift unpaired_trial")
    ap.add_argument("--shift_min", type=float, default=10.0, help="unpaired_shift: smallest time shift (s) of the window start (earlier or later, same recording)")
    ap.add_argument("--shift_max", type=float, default=15.0, help="unpaired_shift: largest time shift (s)")
    ap.add_argument("--noise_std", type=float, default=1.0, help="std of the Gaussian-noise EEG (1 = the scale of the normalised EEG)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the noise and of the unpaired-window draw")
    ap.add_argument("--no_open_ref", action="store_true", help="skip the extra forward with the gate forced open (the ungated reference of the gate table)")
    ap.add_argument("--gate", choices=["hard", "soft", "clamp"], default="hard",
                    help="mask gate of a pair-head checkpoint (sisdr+pair_ce / sisdr+pair_adv) at evaluation: hard = binary, g = 1 if p >= 0.5 else 0 (default); soft = g = p as in training; "
                         "clamp = g = clip((p - gate_lo) / (gate_hi - gate_lo), 0, 1), fully open from p >= gate_hi (no mixture leak), closed up to gate_lo")
    ap.add_argument("--gate_lo", type=float, default=0.3, help="clamp gate: p <= this gives g = 0")
    ap.add_argument("--gate_hi", type=float, default=0.7, help="clamp gate: p >= this gives g = 1")
    ap.add_argument("--gate_threshold", type=float, default=0.5,
                    help="hard gate: open (g = 1) iff p >= this value, else closed (g = 0); default 0.5. Also the open / closed split of the gate table (with --gate soft only that split changes)")
    ap.add_argument("--gate_tau", type=float, default=1.0,
                    help="temperature of the soft gate at evaluation: p = sigmoid(logit / tau), g = p; tau > 1 flattens the gate towards 0.5, tau < 1 sharpens it towards 0 / 1; default 1 = as in training. "
                         "With --gate hard and the default threshold 0.5 it changes nothing (sigmoid(l / tau) >= 0.5 iff l >= 0); it only shifts a non-default --gate_threshold")
    ap.add_argument("--hop_s", type=float, default=5.0,
                    help="hop (s) between consecutive evaluated windows, for every split. 5 = NON-overlapping windows (with the 5 s window length); smaller = overlapping. Overrides the checkpoint's hop settings")
    ap.add_argument("--out_dir", default=None, help="default: <checkpoint dir>/eval_<checkpoint name>")
    ap.add_argument("--max_batches", type=int, default=0, help="0 = every window")
    ap.add_argument("overrides", nargs="*", help="section.key=value overriding the checkpoint's config (data.ds=kul, data.batch_size=32 ...); the window hop is --hop_s")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = TSEConfig.from_dict(state["config"])
    for o in a.overrides:
        key, val = o.split("=", 1)
        import yaml
        sec, k = key.split(".", 1)
        sub = getattr(cfg, sec)
        assert hasattr(sub, k), f"unknown config key {key}"
        setattr(sub, k, yaml.safe_load(val))
    if not any(o.startswith("train.loss=") for o in a.overrides):       # build the model the checkpoint's WEIGHTS describe, whatever its config says (any loss mode loads)
        keys = state["model"].keys()
        seq_head = any(k.startswith("pair_head.seq_") for k in keys)          # PairHeadSeq (the only pair head): its weights do not say adv / ce, trust the config
        kind = cfg.train.loss if (seq_head and cfg.train.loss in PAIR_LOSSES) else "sisdr+pair_adv" if (seq_head or any(k.startswith("pair_head.f_") for k in keys)) else "sisdr+pair_ce" if any(k.startswith("pair_head.") for k in keys) else None
        if kind is None and cfg.train.loss in PAIR_LOSSES:                  # the config says pair head, the weights have none: no head (the loss only matters for the head at evaluation)
            kind = "sisdr"
        if kind is not None and kind != cfg.train.loss:
            print(f"note: the checkpoint's config says train.loss={cfg.train.loss}, its weights are those of {kind}: building the {kind} model", flush=True)
            cfg.train.loss = kind
    out_dir = a.out_dir or os.path.join(os.path.dirname(a.ckpt), "eval_" + os.path.splitext(os.path.basename(a.ckpt))[0])
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load(cfg.enc_ckpt, map_location="cpu", weights_only=False) if cfg.enc_ckpt else None     # arch neurospex: no encoder checkpoint
    enc = cfg.encoder_config(ck["config"] if ck else None)
    del ck
    cfg.data.eval_hop_s = a.hop_s                                     # val / test windows
    enc.data.hop_s = a.hop_s                                          # and the train split, if requested
    if a.hop_s < enc.data.seg_s:
        print(f"note: hop {a.hop_s:g} s < window {enc.data.seg_s:g} s: the evaluated windows overlap by {enc.data.seg_s - a.hop_s:g} s", flush=True)
    requested = a.modes or ["real", "zeros", "noise", "unpaired_shift", "unpaired_trial"]      # the same 5 panels with or without a pair head
    modes = ["real"] + [m for m in dict.fromkeys(requested) if m != "real"]
    split_names = {"val": cfg.dataset_names("val_ds"), "test": cfg.dataset_names("test_ds"), "train": cfg.dataset_names()}
    sets = {sp: [(n, cfg.build_dataset(enc, sp, only=[n])) for n in split_names[sp]] for sp in a.splits
            if sp != "test" or map_has_split(cfg.data.map_csv, "test")}
    ds0 = sets[next(iter(sets))][0][1]
    model = build_tse(cfg, enc, ds0.eeg_sr, ds0.audio_sr, dev)
    assert a.gate_tau > 0, f"--gate_tau must be positive, got {a.gate_tau}"
    model.gate_threshold = a.gate_threshold
    model.gate_tau = a.gate_tau
    if a.gate == "clamp":
        assert 0 <= a.gate_lo < a.gate_hi <= 1, f"need 0 <= --gate_lo < --gate_hi <= 1, got {a.gate_lo}, {a.gate_hi}"
        model.gate_lo, model.gate_hi = a.gate_lo, a.gate_hi
    model.hard_gate_eval = a.gate == "hard"                           # only matters for checkpoints with the paired / unpaired classifier
    print(model.load_light_state_dict(state["model"]), f"| arch {cfg.arch} | epoch {state.get('epoch')} step {state.get('step')}", flush=True)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[cfg.optim.amp]
    use_amp = amp_dtype is not None and dev.type == "cuda"
    tag = f"seg {ds0.seg_s:g}s, hop {ds0.hop_s}" + (f" | {a.gate} gate" + (f", tau {a.gate_tau:g}" if a.gate == "soft" and a.gate_tau != 1 else f", lo {a.gate_lo:g} hi {a.gate_hi:g}" if a.gate == "clamp" else "") if model.pair_gate else "")

    summary = {}
    for sp, dsets in sets.items():
        res = {}
        for n, ds in dsets:
            wrapped = WithUnpaired(ds, a.seed, (a.shift_min, a.shift_max)) if {"unpaired_shift", "unpaired_trial"} & set(modes) else ds
            loader = DataLoader(wrapped, cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers, pin_memory=dev.type == "cuda")
            tqdm.write(f"[{sp}] {n}: evaluating {len(ds)} windows x {len(modes)} EEG modes ({len(loader)} batches of {cfg.data.batch_size})")
            res[n] = eval_windows(model, loader, dev, amp_dtype, use_amp, a.max_batches, modes, a.noise_std, a.seed, desc=f"{sp} {n}", open_ref=not a.no_open_ref)
        summary[sp] = {n: {m: summarise(r) for m, r in rm.items()} for n, rm in res.items()}
        pair_on = "pair_logit" in next(iter(next(iter(res.values())).values()))
        if pair_on:                                                                      # the classifier's accuracy per EEG mode
            for n, rm in res.items():
                for m, r in rm.items():
                    summary[sp][n][m]["pair"] = pair_summary(r, m, rm["real"]["pair_logit"])
                    summary[sp][n][m]["gate"] = gate_summary(r, a.gate_threshold)
        for n in res:                                                                    # compact table
            hdr = f"{'mode':9s} {'acc':>6s} {'att':>7s} {'int':>7s} {'att-int':>8s}" + (f" | {'pair_acc':>8s} {'p_mean':>7s} {'auroc':>6s}" if pair_on else "")
            tqdm.write(f"\n{sp} {n}\n{hdr}  (mixture {summary[sp][n]['real']['sisdr_mix']:.2f} dB)")
            for m in modes:
                s = summary[sp][n][m]
                row = f"{m:9s} {100 * s['decision_acc']:5.1f}% {s['sisdr_att']:7.2f} {s['sisdr_int']:7.2f} {s['att_minus_int']:8.2f}"
                if pair_on:
                    pr = s["pair"]
                    row += f" | {100 * pr['pair_acc']:7.1f}% {pr['p_mean']:7.3f} {pr['auroc_vs_real']:6.3f}" if "auroc_vs_real" in pr else f" | {100 * pr['pair_acc']:7.1f}% {pr['p_mean']:7.3f} {'':>6s}"
                tqdm.write(row)
            if pair_on:                                                                  # what the mask gate did
                have = "ungated" in summary[sp][n]["real"]["gate"]
                tqdm.write(f"\n{sp} {n}: mask gate ({a.gate}) | att / int in dB; open / closed = the windows whose gate was open (p >= gate_threshold) / closed\n"
                           f"{'mode':9s} {'open%':>6s} | {'gated att':>9s} {'int':>7s} {'acc':>6s}" + (f" | {'ungated att':>11s} {'int':>7s} {'acc':>6s}" if have else "") +
                           f" | {'open att':>8s} {'int':>7s} | {'closed att':>10s} {'int':>7s} {'n':>5s}")
                for m in modes:
                    gs = summary[sp][n][m]["gate"]
                    tqdm.write(f"{m:9s} {100 * gs['open_frac']:5.1f}% | {gs['gated']['sisdr_att']:9.2f} {gs['gated']['sisdr_int']:7.2f} {100 * gs['gated']['decision_acc']:5.1f}%"
                               + (f" | {gs['ungated']['sisdr_att']:11.2f} {gs['ungated']['sisdr_int']:7.2f} {100 * gs['ungated']['decision_acc']:5.1f}%" if have else "")
                               + f" | {gs['open']['sisdr_att']:8.2f} {gs['open']['sisdr_int']:7.2f} | {gs['closed']['sisdr_att']:10.2f} {gs['closed']['sisdr_int']:7.2f} {gs['closed']['n']:5d}")
        with open(os.path.join(out_dir, f"windows_{sp}.csv"), "w", newline="") as f:         # one row per (window, mode)
            w = csv.writer(f)
            extra = (["pair_logit", "gate"] if pair_on else []) + (["sisdr_att_open", "sisdr_int_open"] if pair_on and not a.no_open_ref else [])
            w.writerow(["dataset", "mode", "row", "subject", "t_start", "sisdr_att", "sisdr_int", "sisdr_mix"] + extra)
            for n, rm in res.items():
                for m, r in rm.items():
                    for i in range(len(r["sisdr_att"])):
                        w.writerow([n, m, int(r["row"][i]), int(r["subject"][i]), f"{r['t_start'][i]:.3f}", f"{r['sisdr_att'][i]:.3f}",
                                    f"{r['sisdr_int'][i]:.3f}", f"{r['sisdr_mix'][i]:.3f}"] + [f"{r[k][i]:.4f}" for k in extra])
        for fn, fig in ((f"scatter_{sp}.png", scatter_figure(res, sp, tag)),
                        (f"scatter_{sp}_controls.png", controls_figure(res, sp, modes, tag + f" | noise std {a.noise_std:g}") if len(modes) > 1 else None),
                        (f"pair_p_{sp}.png", pair_hist_figure(res, sp, modes, tag) if pair_on else None)):
            if fig is not None:
                fig.savefig(os.path.join(out_dir, fn), dpi=130)
                print("saved", os.path.join(out_dir, fn), flush=True)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
