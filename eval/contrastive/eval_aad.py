"""
AAD accuracy of a trained checkpoint by cosine similarity.

For every EEG window (subject s attending A) the interferer B comes from the dataset's mixture
(mixture = A + B). The EEG and both clean sources are encoded; the decision is "attended = the source with
the larger mean frame-wise cosine to the EEG". Accuracy is reported for decision windows of 1/2/5/10 s,
overall and per subject, with a 95% Wilson interval. A mismatched-EEG control (EEG of another anchor) must
come out at ~50%.

  python eval/contrastive/eval_aad.py --ckpt runs/exp1/best.pt --split test
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "train", "contrastive")]   # repo root (Data, model), config, trainer

from config import Config
from model.TRACE.contrastive_loss import aad_stats
from trainer import load_model_state

ALL_WINDOWS = (1, 2, 5, 10)      # seconds; only those that fit inside the clip length are reported


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--map_csv", default="sparr_trial_map.csv")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--audio_backbone", default=None, help="override the backbone stored in the checkpoint")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = Config.from_dict(ck["config"])                 # the checkpoint carries the config it was trained with
    cfg.data.map_csv = a.map_csv
    if a.audio_backbone:
        cfg.model.audio_backbone = a.audio_backbone
    ds = cfg.build_dataset(a.split)
    model = cfg.build_model(ds.eeg_sr, ds.audio_sr, ds.n_subjects).to(dev)
    load_model_state(model, ck["model"], cfg.model.freeze_audio)
    model.eval()
    print(f"{a.split}: {len(ds)} anchors, epochs trained {ck['epoch']}, device {dev}")

    tot = defaultdict(lambda: [0.0, 0.0])
    per_sub = defaultdict(lambda: [0.0, 0.0])
    WINDOWS = tuple(w for w in ALL_WINDOWS if w <= ds.seg_s + 1e-6)
    last = max(WINDOWS)
    dl = DataLoader(ds, a.batch_size, shuffle=False, num_workers=a.num_workers)
    for i, b in enumerate(dl):
        if a.max_batches and i >= a.max_batches:
            break
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model.aad_eval(b)
        for k, (c, n) in aad_stats(out, b["has_mix"], WINDOWS).items():
            tot[k][0] += float(c); tot[k][1] += n
        for j in torch.nonzero(b["has_mix"]).flatten().tolist():                  # per subject, full window
            for sub, (c, n) in [(int(b["subject"][j]), aad_stats({k: v[j:j + 1] for k, v in out.items()},
                                                                  torch.ones(1, dtype=torch.bool, device=dev),
                                                                  (last,)).get(f"aad_{last}s", (0, 0)))]:
                per_sub[sub][0] += float(c); per_sub[sub][1] += n

    res = {}
    print(f"\n{'decision window':>16} {'AAD acc':>9} {'95% CI':>17} {'n':>7} {'null (should be ~50%)':>24}")
    for w in WINDOWS:
        c, n = tot[f"aad_{w}s"]; cn, nn_ = tot[f"aad_null_{w}s"]
        lo, hi = wilson(c, n)
        res[f"{w}s"] = dict(acc=c / n, ci95=[lo, hi], n=int(n), null_acc=cn / nn_)
        print(f"{w:>14} s {c/n:>9.1%} [{lo:>6.1%},{hi:>6.1%}] {int(n):>7} {cn/nn_:>24.1%}")
    accs = [c / n for c, n in per_sub.values() if n]
    if accs:
        t = torch.tensor(accs)
        res[f"per_subject_{last}s"] = dict(n_subjects=len(accs), mean=t.mean().item(), std=t.std().item() if len(accs) > 1 else 0.0,
                                      min=t.min().item(), max=t.max().item())
        print(f"\nper-subject ({last}s): mean {t.mean():.1%} std {res[f'per_subject_{last}s']['std']:.1%} "
              f"min {t.min():.1%} max {t.max():.1%} over {len(accs)} subjects")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
