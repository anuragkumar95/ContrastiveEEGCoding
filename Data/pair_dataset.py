"""
Contrastive-pair dataset: one anchor -> three groups of mutually-negative windows (time_shift, attn_swap, sub_inv; C3 was removed).

An anchor is one EEG window of subject s listening to stimulus A at time t (plus, when a mixture exists, an interferer B).

  group  members of an anchor's group                                   negatives (members are negatives of each other)
  -----  ------------------------------------------------------------  ---------------------------------------------------
  time_shift    same subject s, same trial, times t, t+d_1 .. t+d_5            time offset   (5): EEG_s(t_k) vs audio_A(t_k)
  attn_swap     same subject s, same time t, stimuli A, X_1 .. X_5             attention     (<= 5): EEG_s(X_k) vs audio_Xk(t)
  sub_inv     TRIPLETS: anchor EEG_s(A, t); +ve_k (k = 1..5): EEG of another subject x_k on the SAME trial A at t; -ve_k: EEG of the same
         subject x_k on a DIFFERENT trial X_k at t (X_1 = the interferer B when x_k heard it)  -> triplet loss, see model/trace/contrastive_loss.py

Every anchor carries its own group of up to 6 (x_k, y_k) pairs; member 0 is the anchor's own pair. Diagonal pairs are positives,
off-diagonal pairs negatives, so each anchor gets a symmetric InfoNCE over its 6 x 6 similarity matrix; a task loss is the mean over
the B anchors. time_shift members differ only by their time offset (>= delta_range[0] from the anchor, >= delta_neg_gap_s from each other).

X_1 is the interferer B (the EEG while attending B) whenever the subjects heard it; the other negatives are random. A subject has only
3-12 trials, so a group can have fewer than 5 stimulus negatives; missing members are zero-padded and flagged invalid.

Preprocessing: EEG normalised per window or with the train per-channel statistics of its dataset; audio resampled, every source
power-normalised to `audio_rms`, mixture gains from a seeded SNR (mix_gains). Attended audio is gain-scaled (audio_pos), the interferer
is audio_int, shifted audio gets audio_pos's gain, and other stimuli (attn_swap) are rescaled to audio_pos's RMS so loudness is no cue.

collate() returns one dict per batch with time_shift / attn_swap / sub_inv entries plus subject / stim / row / t_start / has_mix / audio_int.
Train: negatives are redrawn at every load. Val / test: seeded by the anchor index.
"""
import math
import multiprocessing as mp

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from torch.utils.data.dataloader import default_collate

from Data import eeg_stats
from Data.contrastive_dataset import mix_gains, split_stims, split_subjects, split_unit

N_CH = 64
# BioSemi 64 channel order of every EEG file (KUL and SparrKULee). Left = odd electrode numbers, right = even; midline electrodes stay.
BIOSEMI64 = ("Fp1 AF7 AF3 F1 F3 F5 F7 FT7 FC5 FC3 FC1 C1 C3 C5 T7 TP7 CP5 CP3 CP1 P1 P3 P5 P7 P9 PO7 PO3 O1 Iz Oz POz Pz CPz Fpz Fp2 AF8 AF4 AFz Fz "
             "F2 F4 F6 F8 FT8 FC6 FC4 FC2 FCz Cz C2 C4 C6 T8 TP8 CP6 CP4 CP2 P2 P4 P6 P8 P10 PO8 PO4 O2").split()


def _hemisphere_mirror():
    """Build the channel permutation that swaps every left electrode with its right twin (Fp1<->Fp2, C3<->C4 ...).
    Returns
       Permutation, int ndarray (64,)
    """
    idx = {n: i for i, n in enumerate(BIOSEMI64)}
    perm = list(range(len(BIOSEMI64)))
    for n, i in idx.items():
        k = int("".join(c for c in n if c.isdigit()) or 0)
        if k:
            perm[i] = idx[n.rstrip("0123456789") + str(k + 1 if k % 2 else k - 1)]
    assert sorted(perm) == list(range(N_CH)) and all(perm[perm[i]] == i for i in range(N_CH))
    return np.array(perm)


MIRROR = _hemisphere_mirror()


class PairDataset(Dataset):
    def __init__(self, map_csv="joint_trial_map.csv", split="train", seg_s=5.0, hop_s=5.0,
                 delta_range=(1.0, 5.0), delta_neg_gap_s=None, n_time_negs=5, n_stim_negs=5, n_triplets=5,
                 use_mixture=True, snr_db=(0.0, 0.0), require_diff_speaker=True, audio_rms=0.05,
                 eeg_norm="global", jitter="none", split_by="map", split_fracs=(0.8, 0.1, 0.1), split_seed=0,
                 seed=0, dataset_filter=None, ch_drop_p=0.0, ch_drop_range=(4, 8), swap_pairs=False, swap_p=0.0, isolate_splits=True):
        """Index the recordings of one split and build its anchors.
        ARGS
           map_csv, split, split_by, split_fracs, split_seed : trial map and split selection (split_by 'map' uses its `split` column), str / float
           seg_s, hop_s     : window length and hop (s); hop_s may be {dataset: hop}, float or dict
           delta_range      : time_shift range [min, max] (s), tuple of float
           delta_neg_gap_s  : min gap between two time_shift negatives (s), float or None
           n_time_negs, n_stim_negs, n_triplets : negatives per anchor for time_shift, attn_swap, sub_inv, int
           use_mixture, require_diff_speaker, snr_db, audio_rms : mixture options; snr_db may be {dataset: [lo, hi]}
           eeg_norm, jitter : EEG normalisation and train-time window jitter, str
           seed, dataset_filter : RNG seed; dataset names kept as anchors (joint map), int / list of str
           ch_drop_p, ch_drop_range : train only, probability and [lo, hi] count of zeroed channels per window, float / tuple
           swap_pairs, swap_p : KUL swapped-attention attn_swap; train-time hemisphere-mirror probability, bool / float
           isolate_splits   : look partners / other subjects / stimuli up inside the split's own rows only; bool or {dataset: bool}
        """
        self.swap_p = float(swap_p) if split == "train" else 0.0      # train only: chance an anchor is hemisphere-mirrored
        self._flip = False                                  # set per anchor in __getitem__
        self.swap_pairs = bool(swap_pairs)
        m = pd.read_csv(map_csv)
        if "partner" in m.columns:
            m["partner"] = m["partner"].fillna("")
        assert m.eeg_sr.nunique() == 1
        assert split_by in ("map", "stim", "subject"), split_by
        self.isolate_splits = dict(isolate_splits) if isinstance(isolate_splits, dict) else bool(isolate_splits)
        self.split, self.split_by, self.seed, self.jitter = split, split_by, seed, jitter
        self.ch_drop_p, self.ch_drop_range = float(ch_drop_p) if split == "train" else 0.0, tuple(ch_drop_range)
        self.eeg_sr, self.audio_sr = int(m.eeg_sr[0]), int(m.audio_sr.max())       # recordings at a lower audio rate are resampled up
        self.seg_s, self.hop_s, self.dmin, self.dmax = seg_s, hop_s, float(delta_range[0]), float(delta_range[1])
        assert 0 < self.dmin <= self.dmax, f"delta_range must be [min, max] with 0 < min <= max, got {delta_range}"
        self.dgap = float(delta_neg_gap_s) if delta_neg_gap_s else self.dmin      # min gap between two time_shift negatives
        assert self.dgap <= 2 * self.dmin, "delta_neg_gap_s must be <= 2 * delta_range[0] (the two sides of the anchor are 2 * min apart)"
        self.n_time_negs, self.n_stim_negs, self.n_triplets = n_time_negs, n_stim_negs, n_triplets
        self.use_mix, self.diff_spk, self.audio_rms = use_mixture, require_diff_speaker, float(audio_rms)
        self.snr_db = snr_db if isinstance(snr_db, dict) else tuple(snr_db)
        self.eeg_norm = eeg_norm
        self.n_eeg_seg, self.n_aud_seg = int(round(seg_s * self.eeg_sr)), int(round(seg_s * self.audio_sr))
        self._epoch = mp.Value("i", 0)
        if eeg_norm == "global":                          # train-set per-channel mean/std of each dataset, applied to every split
            assert split_by == "map", "eeg_norm: global needs split_by: map (statistics come from the map's train rows)"
            self._eeg_stats = eeg_stats.load_or_compute(map_csv)

        self._select_rows(m, split, split_by, split_fracs, split_seed)
        self.sub_id = {s: i for i, s in enumerate(sorted(m.subject.unique()))}      # global ids, identical in every split
        self.stim_id = {s: i for i, s in enumerate(sorted(m.stim.unique()))}
        self.n_subjects = len(self.sub_id)
        self.spk = dict(zip(m.stim, m.speaker))
        self.direction = self._directions()               # per row of self.m: 0 = attended ear left, 1 = right, -1 = no label
        self._index_recordings()
        self._build_anchors(dataset_filter)

    # ------------------------------------------------------------------ setup
    def _select_rows(self, m, split, split_by, fracs, seed):
        """Select the rows of this split (self.m) and the rows lookups may use (self._allowed).
        ARGS
           m     : full trial map, DataFrame
           split : train | val | test, str
           split_by : map | stim | subject, str
           fracs : train / val / test fractions, tuple of float
           seed  : split seed, int
        """
        if split_by == "map":
            assert "split" in m.columns, "split_by: map needs a `split` column (build_joint_map.py)"
            self.m = m.reset_index(drop=True)
            self._in_split = (self.m.split == split).to_numpy()
            iso = self.isolate_splits                     # bool, or {dataset: bool} (datasets not listed: true)
            iso_row = np.array([iso.get(d, True) if isinstance(iso, dict) else bool(iso) for d in self.m.dataset])
            loose = (self.m.split == "train").to_numpy() if split == "train" else np.ones(len(self.m), bool)
            self._allowed = np.where(iso_row, self._in_split, loose)   # isolated: every lookup (other subjects, interferers, other stimuli) stays inside this split
            return
        if split_by == "stim":                            # held-out trials; every subject appears in every split
            u = split_unit(m)
            self.m = m[m[u].isin(split_stims(m[u].unique(), fracs, seed)[split])].reset_index(drop=True)
        else:                                             # held-out subjects
            self.m = m[m.subject.isin(split_subjects(m.subject.unique(), fracs, seed)[split])].reset_index(drop=True)
        self._in_split = self._allowed = np.ones(len(self.m), bool)

    def _directions(self):
        """Get the attended ear of every row from a `direction` column, else from the KUL convention (track1 = left, track2 = right).
        Returns
           0 (left) / 1 (right) / -1 (no label, e.g. SparrKULee), int64 ndarray (n_rows,)
        """
        if "direction" in self.m.columns:
            lut = {"l": 0, "left": 0, "0": 0, "r": 1, "right": 1, "1": 1}
            return np.array([lut.get(str(v).strip().lower(), -1) for v in self.m.direction], dtype=np.int64)
        trk = self.m.speaker.astype(str).str.extract(r"track([12])$")[0]
        return trk.map({"1": 0, "2": 1}).fillna(-1).astype(np.int64).to_numpy()

    def _index_recordings(self):
        """Index the allowed rows: by stimulus, by subject, by (subject, stimulus), who heard what."""
        self.by_stim, self.by_sub, self.row_of = {}, {}, {}
        for i, r in enumerate(self.m.itertuples()):
            if self._allowed[i]:
                self.by_stim.setdefault(r.stim, []).append(i)
                self.by_sub.setdefault(r.subject, []).append(i)
                self.row_of[(r.subject, r.stim)] = i
        self.heard = {s: {self.m.stim[i] for i in rows} for s, rows in self.by_sub.items()}
        self.users = {a: {self.m.subject[i] for i in rows} for a, rows in self.by_stim.items()}
        self._index_partners()

    def _index_partners(self):
        """Resolve the swap partner of every row by trial id, across ALL splits: self.partner_row (-1: no partner).
        The partner trial is the other talker's trial of the same subject (KUL: trial i <-> i+4). Only its AUDIO is ever read through this
        lookup (the interferer / swapped-attention window); its EEG never is, so a split's losses stay on that split's own EEG."""
        trial_row = {}
        for i, r in enumerate(self.m.itertuples()):
            key = (r.subject, str(r.trial))
            assert key not in trial_row, f"trial id {key} is not unique in the map"
            trial_row[key] = i
        stim_trial = {(r.subject, r.stim): str(r.trial) for r in self.m.itertuples()}
        self.partner_row = np.full(len(self.m), -1, dtype=np.int64)
        if "partner" in self.m.columns:
            for i, r in enumerate(self.m.itertuples()):
                t = stim_trial.get((r.subject, r.partner)) if r.partner != "" else None
                if t is not None:
                    self.partner_row[i] = trial_row[(r.subject, t)]

    def _build_anchors(self, dataset_filter):
        """Build self.anchors = (row, slot start in s): consecutive hop-spaced slots of every usable trial, leaving room for time shifts.
        ARGS
           dataset_filter : dataset names kept, list of str or None
        """
        keep, self.anchors = (set(dataset_filter) if dataset_filter else None), []
        for i, r in enumerate(self.m.itertuples()):
            if r.usable_s < self.seg_s + 2 * self.dmin or not self._in_split[i] or (keep and r.dataset not in keep):
                continue
            if self._has_partner(i) and self.partner_row[i] < 0:      # KUL: only trial i with its swap trial i+4 (or i-4), looked up by trial id in any split
                continue
            hop = self._hop(i)
            self.anchors += [(i, j * hop) for j in range(int((r.usable_s - self.seg_s) // hop) + 1)]
        self.subjects = sorted({self.m.subject[i] for i, _ in self.anchors})

    def _has_partner(self, row):
        """Check whether the row is a real two-talker mixture whose partner trial is named in the map (KUL, swap_pairs on).
        ARGS
           row : row of self.m, int
        Returns
           True if the row has a partner, bool
        """
        return self.swap_pairs and "partner" in self.m.columns and self.m.partner[row] != ""

    def _hop(self, row):
        """Return the window hop (s) of a row's dataset, float."""
        return self.hop_s[self.m.dataset[row]] if isinstance(self.hop_s, dict) else self.hop_s

    def _snr(self, row):
        """Return the SNR range (dB) of a row's dataset, tuple of float."""
        return tuple(self.snr_db[self.m.dataset[row]]) if isinstance(self.snr_db, dict) else self.snr_db

    def set_epoch(self, e):
        """Set the epoch that seeds the per-trial jitter.
        ARGS
           e : epoch index, int
        """
        self._epoch.value = int(e)

    def __len__(self):
        """Return the number of anchors, int."""
        return len(self.anchors)

    # ------------------------------------------------------------------ signal loading (preprocessing)
    def _eeg(self, row, t):
        """Load a normalised EEG window (with hemisphere mirror and channel dropout when enabled).
        ARGS
           row : row of self.m, int
           t   : window start (s), float
        Returns
           EEG window, float tensor (T, 64)
        """
        a = int(round(t * self.eeg_sr))
        x = np.load(self.m.eeg_path[row], mmap_mode="r")[:, a:a + self.n_eeg_seg]
        x = np.ascontiguousarray(x.T, dtype=np.float32)
        if self.eeg_norm == "window":
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        elif self.eeg_norm == "global":
            mu, sd = self._eeg_stats[self.m.dataset[row] if "dataset" in self.m.columns else "all"]
            x = (x - mu) / (sd + 1e-8)
        if self._flip:                                    # mirror hemispheres (after normalisation, before channel dropout)
            x = np.ascontiguousarray(x[:, MIRROR])
        if self.ch_drop_p > 0:                            # channel dropout (train only)
            r = np.random.default_rng()
            if r.random() < self.ch_drop_p:
                x[:, r.choice(x.shape[1], size=int(r.integers(self.ch_drop_range[0], self.ch_drop_range[1] + 1)), replace=False)] = 0.0
        return torch.from_numpy(x)

    def _wav(self, row, t):
        """Load an audio window resampled to the output rate.
        ARGS
           row : row of self.m, int
           t   : window start (s), float
        Returns
           Waveform, float32 ndarray (n_aud_seg,)
        """
        sr = int(self.m.audio_sr[row])                    # this recording's own rate
        n = int(round(self.seg_s * sr))
        x, _ = sf.read(self.m.wav_path[row], start=int(round(t * sr)), frames=n, dtype="float32")
        assert len(x) == n
        if sr != self.audio_sr:
            g = math.gcd(self.audio_sr, sr)
            x = resample_poly(x, self.audio_sr // g, sr // g).astype(np.float32)
        assert len(x) == self.n_aud_seg, (len(x), self.n_aud_seg)
        return x

    @staticmethod
    def _rms(x):
        """Return the RMS of a waveform, float."""
        return float(np.sqrt((x ** 2).mean()) + 1e-8)

    # ------------------------------------------------------------------ choosing the pairs
    def _rng(self, idx):
        """Create the RNG of one item: fresh entropy in train (new negatives per visit), seeded by the index in val / test.
        ARGS
           idx : anchor index, int
        Returns
           Random generator, np.random.Generator
        """
        return np.random.default_rng() if self.split == "train" else np.random.default_rng([self.seed, idx])

    def _start(self, row, slot, rng):
        """Choose the window start inside a slot (none: slot edge | trial: one phase per trial per epoch | window: random), on the EEG sample grid.
        ARGS
           row  : row of self.m, int
           slot : slot start (s), float
           rng  : item RNG, np.random.Generator
        Returns
           Window start (s), float
        """
        if self.jitter == "none":
            return slot
        usable = self.m.usable_s[row]
        if self.jitter == "trial":
            phase = np.random.default_rng([self.seed, self._epoch.value, 1, row]).uniform(0, self._hop(row))
        else:
            phase = rng.uniform(0, min(self._hop(row), usable - self.seg_s - slot))
        t = np.floor((slot + phase) * self.eeg_sr) / self.eeg_sr
        t = min(t, np.floor((usable - self.seg_s) * self.eeg_sr) / self.eeg_sr)
        return max(float(slot), float(t))

    def _delta(self, rng, t, usable, dmax=None):
        """Draw one time shift with dmin <= |delta| <= dmax whose window stays inside the trial, on the audio sample grid.
        ARGS
           rng    : RNG, np.random.Generator
           t      : anchor start (s), float
           usable : usable trial length (s), float
           dmax   : max |shift| (s), float or None for the configured one
        Returns
           Shift (s), float
        """
        dmax = self.dmax if dmax is None else dmax
        sides = []
        if t >= self.dmin:                                # earlier
            sides.append((-min(dmax, t), -self.dmin))
        hi = min(dmax, usable - self.seg_s - t)
        if hi >= self.dmin:                               # later
            sides.append((self.dmin, hi))
        lo, hi = sides[rng.integers(len(sides))]
        return round(rng.uniform(lo, hi) * self.audio_sr) / self.audio_sr

    def _long_enough(self, subject, stim, t):
        """Check whether the subject's recording of the stimulus still has a full window at t.
        ARGS
           subject : subject name, str
           stim    : stimulus name, str
           t       : window start (s), float
        Returns
           True if the window fits, bool
        """
        r = self.row_of.get((subject, stim))
        return r is not None and self.m.usable_s[r] >= t + self.seg_s

    def _stimuli_at(self, subject, t):
        """List the stimuli a subject heard whose recording has a full window at t.
        ARGS
           subject : subject name, str
           t       : window start (s), float
        Returns
           Stimulus names, set of str
        """
        return {a for a in self.heard.get(subject, ()) if self._long_enough(subject, a, t)}

    def interferer_candidates(self, row, t):
        """List the possible interferers of an anchor: other stimuli the subject heard (real mixtures: the partner talker only).
        ARGS
           row : row of self.m, int
           t   : window start (s), float
        Returns
           Interferer stimulus names, list of str
        """
        s, A = self.m.subject[row], self.m.stim[row]
        if self.partner_row[row] >= 0:                    # real mixture: the partner trial's audio, whichever split it is in
            return [self.m.partner[row]] if self.m.usable_s[self.partner_row[row]] >= t + self.seg_s else []
        pool = [B for B in self.heard[s] if B != A and (not self.diff_spk or self.spk[B] != self.spk[A])]
        own = [B for B in pool if (s, B) in self.row_of and self.m.usable_s[self.row_of[(s, B)]] >= t + self.seg_s]
        return own or self._synthetic_interferers(row, t)

    def _synthetic_interferers(self, row, t):
        """List interferers for a single-talker anchor whose subject heard no other usable stimulus (SparrKULee val / test: one trial per subject):
        any other stimulus of the same dataset, taken from whichever allowed recording holds it. Only its AUDIO is read (never its EEG).
        ARGS
           row : row of self.m, int
           t   : window start (s), float
        Returns
           Interferer stimulus names, sorted list of str
        """
        A, d = self.m.stim[row], self.m.dataset[row]
        out = []
        for B, rows in self.by_stim.items():
            if B != A and (not self.diff_spk or self.spk[B] != self.spk[A]) and any(
                    self.m.dataset[r] == d and self.m.usable_s[r] >= t + self.seg_s for r in rows):
                out.append(B)
        return sorted(out)

    def _pick_interferer(self, rng, row, t):
        """Pick an interferer, preferring one another subject heard together with A (usable by sub_inv).
        ARGS
           rng : RNG, np.random.Generator
           row : row of self.m, int
           t   : window start (s), float
        Returns
           Interferer name, str or None without a mixture
        """
        cands = self.interferer_candidates(row, t) if self.use_mix else []
        if not cands:
            return None
        s, A = self.m.subject[row], self.m.stim[row]
        shared = [b for b in cands if any(x != s and A in self.heard[x] for x in self.users.get(b, ()))]
        pool = shared or cands
        return pool[rng.integers(len(pool))]

    def _pick_other_subject(self, rng, s, A, B, t):
        """Pick another subject s' who heard A (preferably also B), the one among 8 random candidates sharing most stimuli with s.
        ARGS
           rng : RNG, np.random.Generator
           s   : anchor subject, str
           A   : attended stimulus, str
           B   : interferer or None, str or None
           t   : window start (s), float
        Returns
           Subject name, str or None when nobody qualifies
        """
        pool = [x for x in self.users[A] if x != s and self._long_enough(x, A, t)]
        if B is not None:
            pool = [x for x in pool if self._long_enough(x, B, t)] or pool
        if not pool:
            return None
        mine = self._stimuli_at(s, t) - {A}
        tries = [pool[i] for i in rng.permutation(len(pool))[:8]]
        return max(tries, key=lambda x: len(mine & self._stimuli_at(x, t)))

    def _pick_stimuli(self, rng, s, sp, A, B, t):
        """Pick the stimuli of the attn_swap group: A then up to n_stim_negs others heard by s (and s'), B first.
        ARGS
           rng : RNG, np.random.Generator
           s, sp : subject and other subject (or None), str
           A, B  : attended stimulus and interferer (or None), str
           t     : window start (s), float
        Returns
           [A, X_1 .. X_k], list of str
        """
        ok = self._stimuli_at(s, t) - {A}
        if sp is not None:
            ok &= self._stimuli_at(sp, t)
        first = [B] if B in ok else []
        rest = sorted(ok - set(first))
        rest = [rest[i] for i in rng.permutation(len(rest))]
        return [A] + (first + rest)[:self.n_stim_negs]

    # ------------------------------------------------------------------ the groups
    def _attended_audio(self, row, t, A, B):
        """Load the attended window and mix gains.
        ARGS
           row  : row of self.m, int
           t    : window start (s), float
           A, B : attended stimulus and interferer (or None), str
        Returns
           (raw attended window ndarray (N,), gain applied to it, gain-scaled interferer ndarray (N,)); audio_pos = gain * window
        """
        s = self.m.subject[row]
        wA = self._wav(row, t)
        rmsA = self._rms(wA)
        nA = self.audio_rms / rmsA if self.audio_rms else 1.0               # power-normalise
        if B is None:
            return wA, nA, np.zeros(self.n_aud_seg, np.float32)
        wB = self._wav(self._interferer_row(row, B), t)
        rmsB = self._rms(wB)
        nB = self.audio_rms / rmsB if self.audio_rms else 1.0
        gA, gB = mix_gains(rmsA * nA, rmsB * nB, self.stim_id[A], self.stim_id[B], t, self._snr(row), self.seed)
        return wA, float(gA * nA), (gB * nB * wB).astype(np.float32)

    def _interferer_row(self, row, B):
        """Return the row whose audio is the interferer B of an anchor: its partner trial (any split), the subject's own row of B, else any subject's row of B."""
        if self.partner_row[row] >= 0:
            return int(self.partner_row[row])
        own = self.row_of.get((self.m.subject[row], B))
        if own is not None:
            return own
        d = self.m.dataset[row]                                             # synthetic interferer: another subject's recording of B (audio only)
        return next(r for r in self.by_stim[B] if self.m.dataset[r] == d)

    def _spaced_shifts(self, rng, t, usable, dmax):
        """Draw the time_shift offsets: dmin <= |shift| <= dmax, window inside the trial, any two at least dgap apart (by construction).
        ARGS
           rng    : RNG, np.random.Generator
           t      : anchor start (s), float
           usable : usable trial length (s), float
           dmax   : max |shift| (s), float
        Returns
           Shifts (s) relative to the anchor, list of float; fewer than n_time_negs when the trial leaves no room (caller pads and masks)
        """
        g, k, sr = self.dgap, self.n_time_negs, self.audio_sr
        sides = []
        if t >= self.dmin:                                                  # earlier
            sides.append((-min(dmax, t), -self.dmin))
        hi = min(dmax, usable - self.seg_s - t)
        if hi >= self.dmin:                                                 # later
            sides.append((self.dmin, hi))
        cap = [int(np.floor((h - l) / g + 1e-9)) + 1 for l, h in sides]      # most points a side holds at gap g
        k = min(k, sum(cap))
        if len(sides) == 1:
            split = [k]
        else:
            n0 = int(rng.integers(max(0, k - cap[1]), min(k, cap[0]) + 1))
            split = [n0, k - n0]
        out = []
        for (lo, hi), m in zip(sides, split):
            if m:
                out += (np.sort(rng.uniform(lo, hi - (m - 1) * g, m)) + g * np.arange(m)).tolist()
        out = np.asarray(out)
        rng.shuffle(out)                                                    # member order carries no information
        return [round(x * sr) / sr for x in out]

    def _time_group(self, rng, row, t, gain, wA):
        """Build the time_shift group: member 0 = the anchor, members 1.. = the same trial at shifted times (padding members are masked in `ok`).
        ARGS
           rng  : RNG, np.random.Generator
           row  : row of self.m, int
           t    : anchor start (s), float
           gain : gain applied to the attended audio, float
           wA   : raw attended window, ndarray (N,)
        Returns
           (eeg (M, T, 64), audio (M, N), ok (M, M) valid negative pairs, delta (M,) |shift|, times (M,), n_valid), M = 1 + n_time_negs
        """
        usable = self.m.usable_s[row]
        deltas = self._spaced_shifts(rng, t, usable, self.dmax)
        n_valid = len(deltas)
        times = [t] + [t + d for d in deltas]
        times += [times[1]] * (self.n_time_negs - n_valid)                  # padding members (masked below)
        eeg = torch.stack([self._eeg(row, tau) for tau in times])
        audio = [wA] + [self._wav(row, tau) for tau in times[1:]]
        audio = torch.from_numpy(np.stack([(gain * w).astype(np.float32) for w in audio]))
        n = len(times)
        gap = np.abs(np.subtract.outer(times, times))
        need = np.full((n, n), self.dgap - 1e-3)                            # negative vs negative (1e-3: audio-grid rounding)
        need[0, :] = need[:, 0] = self.dmin - 1e-6                          # anchor vs negative
        member = np.arange(n) <= n_valid
        ok = torch.from_numpy((gap >= need) & ~np.eye(n, dtype=bool) & member[:, None] & member[None, :])
        delta = torch.tensor(np.abs(np.asarray(times) - t), dtype=torch.float32)         # |shift| of each member from the anchor (member 0: 0)
        return eeg, audio, ok, delta, times, n_valid

    def _swap_group(self, row, B, times, n_valid, audio_pos):
        """Build the KUL swapped-attention negatives: the other talker B at t and at the time_shift offsets, at the attended audio's loudness.
        ARGS
           row       : anchor row of self.m, int
           B         : other talker's stimulus, str
           times     : time_shift member start times, list of float
           n_valid   : number of valid time_shift negatives, int
           audio_pos : attended audio, ndarray (N,)
        Returns
           (audio (1 + n_time_negs, N), ok (1 + n_time_negs,) bool)
        """
        K = self.n_time_negs
        audio, ok = torch.zeros(1 + K, self.n_aud_seg), torch.zeros(1 + K, dtype=torch.bool)
        r, ref = self._interferer_row(row, B), self._rms(audio_pos)
        taus = [times[0]] + list(times[1:1 + K])
        for k, tau in enumerate(taus):
            if k > n_valid or self.m.usable_s[r] < tau + self.seg_s:
                continue
            w = self._wav(r, tau)
            audio[k], ok[k] = torch.from_numpy((w * (ref / self._rms(w))).astype(np.float32)), True
        return audio, ok

    def _stimulus_group(self, s, sp, stims, t, audio_pos, load_sp=True):
        """Build the attn_swap group: the stimuli [A, X_1 ..] at time t (zero-padded, flagged valid).
        ARGS
           s, sp     : subject and other subject (or None), str
           stims     : stimulus names, list of str
           t         : window start (s), float
           audio_pos : attended audio, ndarray (N,)
           load_sp   : also load s' EEG, bool
        Returns
           (EEG of s, EEG of s', audio, valid flags of s, valid flags of s'), shapes (K1, T, 64) / (K1, N) / (K1,)
        """
        K1 = self.n_stim_negs + 1
        eeg_s, eeg_sp = torch.zeros(K1, self.n_eeg_seg, N_CH), torch.zeros(K1, self.n_eeg_seg, N_CH)
        audio, ok_s, ok_sp = torch.zeros(K1, self.n_aud_seg), torch.zeros(K1, dtype=torch.bool), torch.zeros(K1, dtype=torch.bool)
        ref = self._rms(audio_pos)
        for k, stim in enumerate(stims):
            r = self.row_of[(s, stim)]
            eeg_s[k], ok_s[k] = self._eeg(r, t), True
            if sp is not None and load_sp:
                eeg_sp[k], ok_sp[k] = self._eeg(self.row_of[(sp, stim)], t), True
            if k == 0:
                audio[0] = torch.from_numpy(audio_pos)
            else:
                w = self._wav(r, t)
                audio[k] = torch.from_numpy((w * (ref / self._rms(w))).astype(np.float32))      # same loudness as the attended audio
        return eeg_s, eeg_sp, audio, ok_s, ok_sp

    def _triplet_group(self, rng, s, A, t, B):
        """Build the sub_inv triplets: +ve_k = another subject on the same trial A at t, -ve_k = the same subject on another trial X_k (B first when heard).
        ARGS
           rng : RNG, np.random.Generator
           s   : anchor subject, str
           A   : attended stimulus, str
           t   : window start (s), float
           B   : interferer or None, str or None
        Returns
           (eeg_p (P, T, 64), eeg_n (P, T, 64), subject ids (P,), valid (P,)); unused slots are zero-padded and invalid
        """
        P = self.n_triplets
        eeg_p, eeg_n = torch.zeros(P, self.n_eeg_seg, N_CH), torch.zeros(P, self.n_eeg_seg, N_CH)
        sub_p, ok = torch.full((P,), -1, dtype=torch.long), torch.zeros(P, dtype=torch.bool)
        pool = sorted(x for x in self.users[A] if x != s and self._long_enough(x, A, t))
        pool = [pool[i] for i in rng.permutation(len(pool))]
        if B is not None:
            pool.sort(key=lambda x: not self._long_enough(x, B, t))
        for k, x in enumerate(pool[:P]):
            cand = sorted(self._stimuli_at(x, t) - {A})
            if not cand:
                continue
            X = B if (k == 0 and B in cand) else cand[rng.integers(len(cand))]
            eeg_p[k], eeg_n[k] = self._eeg(self.row_of[(x, A)], t), self._eeg(self.row_of[(x, X)], t)
            sub_p[k], ok[k] = self.sub_id[x], True
        return eeg_p, eeg_n, sub_p, ok

    def __getitem__(self, idx):
        """Build the groups of one anchor.
        ARGS
           idx : anchor index, int
        Returns
           Dict of the time_shift / attn_swap / sub_inv groups and anchor metadata (see collate)
        """
        row, slot = self.anchors[idx]
        rng = self._rng(idx)
        self._flip = self.swap_p > 0 and np.random.default_rng().random() < self.swap_p      # fresh entropy; same orientation for the whole anchor
        t = self._start(row, slot, rng)
        s, A = self.m.subject[row], self.m.stim[row]
        B = self._pick_interferer(rng, row, t)
        sp = self._pick_other_subject(rng, s, A, B, t)
        swap = B is not None and self._has_partner(row)                     # KUL: attn_swap = swapped attention (_swap_group); the other stimuli are not used
        stims = [A] if swap else self._pick_stimuli(rng, s, sp, A, B, t)

        wA, gain, audio_int = self._attended_audio(row, t, A, B)
        audio_pos = (gain * wA).astype(np.float32)
        time_eeg, time_audio, time_ok, time_delta, times, n_valid = self._time_group(rng, row, t, gain, wA)
        stim_eeg_s, stim_eeg_sp, stim_audio, ok_s, ok_sp = self._stimulus_group(s, sp, stims, t, audio_pos, load_sp=False)   # s' EEG no longer used
        trip_eeg_p, trip_eeg_n, trip_sub, trip_ok = self._triplet_group(rng, s, A, t, B)
        if swap:
            swap_audio, swap_ok = self._swap_group(row, B, times, n_valid, audio_pos)
        else:
            swap_audio, swap_ok = torch.zeros(1 + self.n_time_negs, self.n_aud_seg), torch.zeros(1 + self.n_time_negs, dtype=torch.bool)
        return dict(swap_audio=swap_audio, swap_ok=swap_ok, direction=int(self.direction[row]),
                    subject=self.sub_id[s], subject2=self.sub_id[sp] if sp is not None else -1, stim=self.stim_id[A],
                    row=row, t_start=torch.tensor(t), has_mix=B is not None, audio_int=torch.from_numpy(audio_int),
                    int_stim=self.stim_id.get(B, -2) if B is not None else -1,        # stimulus id of the interferer (-1: no mixture); for C3 false-negative masks
                    time_eeg=time_eeg, time_audio=time_audio, time_ok=time_ok, time_delta=time_delta,
                    stim_eeg_s=stim_eeg_s, stim_eeg_sp=stim_eeg_sp, stim_audio=stim_audio, stim_ok_s=ok_s, stim_ok_sp=ok_sp,
                    trip_eeg_p=trip_eeg_p, trip_eeg_n=trip_eeg_n, trip_sub=trip_sub, trip_ok=trip_ok)

    # ------------------------------------------------------------------ batching
    @staticmethod
    def collate(items):
        """Collate anchors into one batch dict.
        ARGS
           items : outputs of __getitem__, list of dict
        Returns
           {time_shift: eeg (B,6,T,64) audio (B,6,N) ok (B,6,6) subject delta; attn_swap: eeg (B,6,T,64) audio (B,6,N) valid (B,6) subject
           swap_audio swap_ok; sub_inv: eeg_a (B,T,64) eeg_p eeg_n (B,P,T,64) valid (B,P) subject_a subject_p; plus subject / stim / row /
           t_start / has_mix / audio_int / int_stim / direction}, dict of tensors
        """
        b = default_collate(items)
        return dict(
            subject=b["subject"], direction=b["direction"], stim=b["stim"], row=b["row"], t_start=b["t_start"], has_mix=b["has_mix"], audio_int=b["audio_int"], int_stim=b["int_stim"],
            time_shift=dict(eeg=b["time_eeg"], audio=b["time_audio"], ok=b["time_ok"], subject=b["subject"], delta=b["time_delta"]),
            attn_swap=dict(eeg=b["stim_eeg_s"], audio=b["stim_audio"], valid=b["stim_ok_s"], subject=b["subject"], swap_audio=b["swap_audio"], swap_ok=b["swap_ok"]),
            sub_inv=dict(eeg_a=b["stim_eeg_s"][:, 0], eeg_p=b["trip_eeg_p"], eeg_n=b["trip_eeg_n"], valid=b["trip_ok"],
                    subject_a=b["subject"], subject_p=b["trip_sub"]))
