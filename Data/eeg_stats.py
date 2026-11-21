"""
Per-dataset, per-channel EEG mean / std for global standardisation (data.eeg_norm: global).

Statistics are computed on the TRAIN recordings only (rows whose `split` is train) and are then applied unchanged to every
split (train, val, test), so nothing about held-out recordings enters the normalisation. One (mean, std) vector pair of length
n_channels per dataset (sparr, kul), computed over all time samples of the usable part of each recording.

The result is cached next to the map (joint_trial_map.eegstats.npz). build_joint_map.py writes it; the dataset recomputes it
only if the file is missing or the set of train recordings changed (numpy + csv only, so it needs no torch).
"""
import csv
import hashlib
import os

import numpy as np

CHUNK = 1 << 18        # samples per read, keeps memory small for the mmapped recordings


def stats_path(map_csv):
    return os.path.splitext(map_csv)[0] + ".eegstats.npz"


def train_rows(map_csv):
    rows = [r for r in csv.DictReader(open(map_csv))]
    assert rows and "split" in rows[0], "global EEG statistics need a map with a `split` column"
    return [r for r in rows if r["split"] == "train"]


def _key(rows):
    return hashlib.md5("\n".join(sorted(r["eeg_path"] for r in rows)).encode()).hexdigest()


def compute(rows, verbose=True):
    """rows: train recordings (dicts with eeg_path, eeg_sr, usable_s, optional dataset). -> {dataset: (mean[C], std[C], n_samples)}"""
    acc = {}
    for k, r in enumerate(rows):
        x = np.load(r["eeg_path"], mmap_mode="r")                                    # (C, T)
        n = int(float(r["usable_s"]) * float(r["eeg_sr"]))
        a = acc.setdefault(r.get("dataset") or "all", [np.zeros(x.shape[0]), np.zeros(x.shape[0]), 0])
        for s in range(0, min(n, x.shape[1]), CHUNK):
            c = np.asarray(x[:, s:min(s + CHUNK, n)], dtype=np.float64)
            a[0] += c.sum(1); a[1] += (c * c).sum(1); a[2] += c.shape[1]
        if verbose and (k + 1) % 100 == 0:
            print(f"  eeg stats: {k + 1}/{len(rows)} recordings", flush=True)
    out = {}
    for name, (s1, s2, n) in acc.items():
        mean = s1 / n
        out[name] = (mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12)), n)
    return out


def save(map_csv, rows, stats):
    path = stats_path(map_csv)
    tmp = path + f".tmp{os.getpid()}.npz"
    np.savez(tmp, key=_key(rows), names=np.array(list(stats)),
             **{f"{k}_mean": v[0] for k, v in stats.items()}, **{f"{k}_std": v[1] for k, v in stats.items()},
             **{f"{k}_n": v[2] for k, v in stats.items()})
    os.replace(tmp, path)                                                              # atomic: parallel ranks cannot corrupt it
    return path


def load_or_compute(map_csv):
    """{dataset: (mean[C] float32, std[C] float32)} from the cache, recomputed (and cached) if missing or stale."""
    rows = train_rows(map_csv)
    path = stats_path(map_csv)
    if os.path.exists(path):
        z = np.load(path)
        if str(z["key"]) == _key(rows):
            return {str(n): (z[f"{n}_mean"].astype(np.float32), z[f"{n}_std"].astype(np.float32)) for n in z["names"]}
    print(f"computing global EEG statistics from {len(rows)} train recordings -> {path}", flush=True)
    stats = compute(rows)
    save(map_csv, rows, stats)
    return {k: (v[0].astype(np.float32), v[1].astype(np.float32)) for k, v in stats.items()}
