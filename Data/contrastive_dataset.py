"""
SparrKULee contrastive-pair dataset with synthetic two-talker mixtures.

(Also used for KUL, whose mixtures are real: the interferer is then the other track of the same part, see
interferer_candidates.) SparrKULee is single-talker, so mixtures are made here: for an anchor window (subject s, attended
stimulus A, start t) we pick an interferer stimulus B (different stimulus AND different speaker, heard
by the same subject in another trial) and define the mixture
        M = gA*A[t:t+T] + gB*B[t:t+T]
with gains from an SNR seeded by the UNORDERED pair {A,B} and t, so M is identical whichever of the two
is the attended talker. The EEG of "attending A" is the EEG recorded while the subject listened to A,
and "attending B" the EEG recorded while listening to B (premise: this recording stands in for attending
that talker in the mixture).

Every item carries what the three constructions need (positive pairs are (EEG, audio_pos)):

  C1  same subject, same trial, mismatched time
        +  eeg           , audio_pos
        -  eeg           , audio_neg_time    A's audio of the same trial shifted by delta (dmin<=|delta|<=dmax)
  C2  same subject, same mixture, swapped attention
        -  eeg_swap      , audio_pos         EEG of s while listening to B (same t); audio_pos is the
                                             attended source for eeg and the interferer for eeg_swap
  C3  different subject, same trial/mixture, same time stamps
        +  eeg_subj2     , audio_pos         s' listened to A
        -  eeg_subj2_neg , audio_pos         s' (preferably the same s') listened to B  -> attended the other talker

audio_pos / audio_neg_time / audio_int are the gain-scaled clean components, so mixture == audio_pos + audio_int.
Trials come from our own map (build_trial_map.py); segments are generated here, not from the csv.
"""
import math
import multiprocessing as mp

from Data import eeg_stats
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import Dataset, DataLoader, Sampler


def split_subjects(subjects, fracs=(0.8, 0.1, 0.1), seed=0):
    """Deterministic subject-wise split (the csv's own split column is not used)."""
    s = sorted(subjects)
    np.random.default_rng(seed).shuffle(s)
    n = len(s)
    a, b = int(round(fracs[0] * n)), int(round((fracs[0] + fracs[1]) * n))
    return {"train": s[:a], "val": s[a:b], "test": s[b:]}


def split_unit(m):
    """Column whose values are held out together in a trial-wise split: `part` where the map has one (KUL: the two recordings of
    a part, attend track1 / track2, share one real mixture, so they must stay in the same split), else `stim`."""
    return "part" if "part" in m.columns else "stim"


def split_stims(stims, fracs=(0.8, 0.1, 0.1), seed=0):
    """Deterministic trial-wise split: whole stimuli (trials) are held out, every subject appears in every split.
    Splitting by stimulus (not by recording) keeps held-out audio out of training and keeps all subjects who heard a
    held-out stimulus in the same split, so the C3 pairs still exist."""
    return split_subjects(stims, fracs, seed)


def mix_gains(rmsA, rmsB, idA, idB, t, snr_range, seed, rng=None):
    """Gains (gA, gB) so the mixture is the same for (A,B) and (B,A): SNR is defined for the
    lower-id stimulus over the higher-id one and drawn from a generator keyed by the unordered pair."""
    lo, hi = min(idA, idB), max(idA, idB)
    snr = (rng or np.random.default_rng([seed, 7, lo, hi, int(round(t * 1000))])).uniform(*snr_range)     # rng given = fresh draw per visit
    r = 10 ** (snr / 20)                      # amplitude ratio lo/hi
    # work in (lo, hi) space: g_lo = 1, g_hi = rms_lo / (rms_hi * r)
    rms_lo, rms_hi = (rmsA, rmsB) if idA == lo else (rmsB, rmsA)
    g_hi = rms_lo / (rms_hi * r + 1e-12)
    return (1.0, g_hi) if idA == lo else (g_hi, 1.0)


class SparrContrastiveDataset(Dataset):
    def __init__(self, map_csv="sparr_trial_map.csv", split="train", seg_s=10.0, hop_s=10.0,
                 delta_min_s=1.0, delta_max_s=5.0, use_mixture=True, snr_db=(-5.0, 5.0),
                 require_diff_speaker=True, eeg_norm="window", jitter="none", n_time_negs=1, subj_resample="epoch",
                 delta_max_range=(), n_time_negs_range=(), snr_resample="epoch", subj_neg_independent=False,
                 split_fracs=(0.8, 0.1, 0.1), split_seed=0, split_by="stim", seed=0, dataset_filter=None, audio_rms=0.05):
        """hop_s / snr_db may be a number / [lo, hi] or a dict {dataset name: ...} for a joint map (column `dataset`).
        split_by "map" uses the map's own `split` column (joint_trial_map.csv): train rows are the train split, val rows the val
        split. The train split only looks partners up among train rows, so a held-out recording never reaches training;
        the val split looks them up among all rows. dataset_filter (names) keeps only those datasets' rows as anchors.
        audio_rms: every source window (attended, interferer) is power-normalised to this RMS BEFORE the SNR gains are applied
        (0 = off), so neither talker can be told apart by loudness and all windows sit in the same amplitude range."""
        m = pd.read_csv(map_csv)
        if "partner" in m.columns:
            m["partner"] = m["partner"].fillna("")
        assert m.eeg_sr.nunique() == 1
        self.eeg_sr = int(m.eeg_sr[0])
        self.audio_sr = int(m.audio_sr.max())                   # output rate; recordings at a lower rate are resampled to it
        self.seg_s, self.hop_s, self.dmin, self.dmax = seg_s, hop_s, delta_min_s, delta_max_s
        self.use_mix, self.diff_spk, self.audio_rms = use_mixture, require_diff_speaker, float(audio_rms)
        self.snr_db = snr_db if isinstance(snr_db, dict) else tuple(snr_db)
        self.eeg_norm, self.seed, self.jitter, self.n_time_negs = eeg_norm, seed, jitter, n_time_negs
        assert subj_resample in ("epoch", "visit") and snr_resample in ("epoch", "visit")
        # Extra per-visit variety, TRAIN split only (val/test keep the fixed settings above so their numbers stay comparable):
        #   delta_max_range [lo, hi]   delta_max drawn log-uniformly per sample (lo >= delta_min_s)
        #   n_time_negs_range [lo, hi] number of C1 negatives drawn per sample; batches are padded to hi, `time_neg_mask` marks the real ones
        #   snr_resample visit         mixture SNR drawn fresh every load instead of keyed on (A, B, t)
        #   subj_neg_independent       C3 negative subject s'_neg drawn independently of s' (default: reuse s' when it heard B)
        self.dmax_range = tuple(delta_max_range)
        self.ntn_range = tuple(int(x) for x in n_time_negs_range)
        assert not self.dmax_range or (len(self.dmax_range) == 2 and delta_min_s <= self.dmax_range[0] <= self.dmax_range[1])
        assert not self.ntn_range or (len(self.ntn_range) == 2 and 1 <= self.ntn_range[0] <= self.ntn_range[1])
        self.snr_resample, self.subj_neg_indep = snr_resample, bool(subj_neg_independent)
        self.subj_resample = subj_resample          # C3 partner s': "epoch" = fixed per (epoch, anchor) (old behaviour) | "visit" = new draw every time the anchor is loaded (train only)
        if eeg_norm == "global":                                 # train-set per-channel mean/std per dataset, applied to every split
            assert split_by == "map", "eeg_norm: global needs split_by: map (the statistics come from the map's train rows)"
            self._eeg_stats = eeg_stats.load_or_compute(map_csv)
        self.n_eeg_seg = int(round(seg_s * self.eeg_sr))
        self.n_aud_seg = int(round(seg_s * self.audio_sr))
        self._epoch = mp.Value("i", 0)

        assert split_by in ("stim", "subject", "map"), split_by
        anchor_ok = lambda i: True
        if split_by == "map":                                   # the map says which recordings are train / val
            assert "split" in m.columns, "split_by: map needs a `split` column (build_joint_map.py)"
            self.m = m.reset_index(drop=True)
            in_split = (self.m.split == split).to_numpy()
            self._allowed = (self.m.split == "train").to_numpy() if split == "train" else np.ones(len(self.m), bool)
            anchor_ok = lambda i: bool(in_split[i])
        elif split_by == "stim":                                # held-out trials, all subjects in every split
            u = split_unit(m)
            self.m = m[m[u].isin(split_stims(m[u].unique(), split_fracs, split_seed)[split])].reset_index(drop=True)
        else:                                                   # held-out subjects
            self.m = m[m.subject.isin(split_subjects(m.subject.unique(), split_fracs, split_seed)[split])].reset_index(drop=True)
        if split_by != "map":
            self._allowed = np.ones(len(self.m), bool)
        self.split, self.split_by = split, split_by
        self.sub_id = {s: i for i, s in enumerate(sorted(m.subject.unique()))}      # global ids
        self.n_subjects = len(self.sub_id)
        self.stim_id = {s: i for i, s in enumerate(sorted(m.stim.unique()))}
        self.spk = dict(zip(m.stim, m.speaker))

        # lookups restricted to this split, so a partner never comes from another split
        self.by_stim, self.by_sub, self.row_of = {}, {}, {}
        for i, r in enumerate(self.m.itertuples()):
            if not self._allowed[i]:
                continue
            self.by_stim.setdefault(r.stim, []).append(i)
            self.by_sub.setdefault(r.subject, []).append(i)
            self.row_of[(r.subject, r.stim)] = i
        self.heard = {s: {self.m.stim[i] for i in rows} for s, rows in self.by_sub.items()}
        self.users = {a: {self.m.subject[i] for i in rows} for a, rows in self.by_stim.items()}

        # anchors = SLOTS of hop_s seconds in each trial; a slot's window start is its left edge, or, with
        # jitter (train), a fresh random time inside the slot every epoch. Room is kept for the C1 time-shift.
        self.anchors = []
        keep = set(dataset_filter) if dataset_filter else None
        for i, r in enumerate(self.m.itertuples()):
            if r.usable_s < seg_s + 2 * delta_min_s or not anchor_ok(i) or (keep and r.dataset not in keep):
                continue
            hop = self._hop(i)
            k = int((r.usable_s - seg_s) // hop) + 1
            self.anchors += [(i, j * hop) for j in range(k)]
        self.subjects = sorted({self.m.subject[i] for i, _ in self.anchors})
        self._rms = {}

    # ------------------------------------------------------------------ io
    def _hop(self, row):
        return self.hop_s[self.m.dataset[row]] if isinstance(self.hop_s, dict) else self.hop_s

    def _snr(self, row):
        return tuple(self.snr_db[self.m.dataset[row]]) if isinstance(self.snr_db, dict) else self.snr_db

    def set_epoch(self, e):
        self._epoch.value = int(e)

    def __len__(self):
        return len(self.anchors)

    def _eeg(self, row, t):
        a = int(round(t * self.eeg_sr))
        x = np.load(self.m.eeg_path[row], mmap_mode="r")[:, a:a + self.n_eeg_seg]
        x = np.ascontiguousarray(x.T, dtype=np.float32)                              # (T, 64)
        if self.eeg_norm == "window":
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        elif self.eeg_norm == "global":
            mu, sd = self._eeg_stats[self.m.dataset[row] if "dataset" in self.m.columns else "all"]
            x = (x - mu) / (sd + 1e-8)
        return torch.from_numpy(x)

    def _wav(self, row, t):
        sr = int(self.m.audio_sr[row])                                   # this recording's own rate
        n = int(round(self.seg_s * sr))
        x, _ = sf.read(self.m.wav_path[row], start=int(round(t * sr)), frames=n, dtype="float32")
        assert len(x) == n
        if sr != self.audio_sr:                                          # joint map: bring every recording to the output rate
            g = math.gcd(self.audio_sr, sr)
            x = resample_poly(x, self.audio_sr // g, sr // g).astype(np.float32)
        assert len(x) == self.n_aud_seg, (len(x), self.n_aud_seg)
        return x

    # --------------------------------------------------------------- pair selection
    def _delta(self, rng, t, usable, dmax=None):
        """C1: |delta| in [dmin, dmax], audio window must stay inside the trial."""
        dmax = self.dmax if dmax is None else dmax
        opts = []
        if t >= self.dmin:                                                 # earlier audio
            opts.append((-min(dmax, t), -self.dmin))
        hi = min(dmax, usable - self.seg_s - t)
        if hi >= self.dmin:                                                # later audio
            opts.append((self.dmin, hi))
        lo, hi = opts[rng.integers(len(opts))]
        return round(rng.uniform(lo, hi) * self.audio_sr) / self.audio_sr

    def interferer_candidates(self, row, t):
        """Interferer stimuli B for this anchor, heard by the same subject in another trial and long enough at t.
        Synthetic mixtures (SparrKULee): any other stimulus of a different speaker.
        Real mixtures (map has a `partner` column, e.g. KUL): only the other talker of the same recorded mixture."""
        s, A = self.m.subject[row], self.m.stim[row]
        if "partner" in self.m.columns and self.m.partner[row] != "":      # real mixture (KUL rows of a joint map)
            pool = [self.m.partner[row]]
        else:
            pool = [B for B in self.heard[s] if B != A and (not self.diff_spk or self.spk[B] != self.spk[A])]
        return [B for B in pool if (s, B) in self.row_of and self.m.usable_s[self.row_of[(s, B)]] >= t + self.seg_s]

    def _subj2_options(self, s, A, B):
        """s' != s who heard A (C3+) and subjects who heard B (C3-). Returns (pos_users, neg_users)."""
        return ([x for x in self.users[A] if x != s],
                [x for x in self.users[B] if x != s] if B is not None else [])

    def _choose(self, rng, items):
        return items[rng.integers(len(items))]

    def _start(self, rng, row, slot):
        """Window start. jitter:
          none   slot edge (fixed grid) - used for val/test so their numbers compare across epochs
          trial  one random phase in [0, hop) per trial per epoch, shared by all its windows: windows do not overlap
                 within an epoch (except a last window clamped to the trial end), start times change every epoch
          window an independent random start inside every slot (more joint variety, but neighbours can overlap)
        Starts are snapped down to the EEG sample grid (1/64 s = a whole number of audio samples)."""
        if self.jitter == "none":
            return slot
        usable = self.m.usable_s[row]
        if self.jitter == "trial":      # full-slot phase; only a last window that would overrun is clamped to the trial end
            phase = np.random.default_rng([self.seed, self._epoch.value, 1, row]).uniform(0, self._hop(row))
        else:
            phase = rng.uniform(0, min(self._hop(row), usable - self.seg_s - slot))
        t = np.floor((slot + phase) * self.eeg_sr) / self.eeg_sr
        t = min(t, np.floor((usable - self.seg_s) * self.eeg_sr) / self.eeg_sr)   # window must stay inside the trial
        return max(float(slot), float(t))

    def __getitem__(self, idx):
        row, slot = self.anchors[idx]
        rng = np.random.default_rng([self.seed, self._epoch.value, idx])
        t = self._start(rng, row, slot)
        r = self.m.iloc[row]
        s, A = r.subject, r.stim
        z = lambda: torch.zeros(self.n_eeg_seg, 64)

        fresh = self.split == "train"                  # per-visit draws (OS entropy) only in training
        vrng = np.random.default_rng() if fresh else rng
        dmax = self.dmax
        if fresh and self.dmax_range:                  # delta_max per sample, log-uniform
            dmax = float(np.exp(vrng.uniform(np.log(self.dmax_range[0]), np.log(self.dmax_range[1]))))
        K = self.n_time_negs
        if fresh and self.ntn_range:                   # number of C1 negatives per sample
            K = int(vrng.integers(self.ntn_range[0], self.ntn_range[1] + 1))
        Kmax = self.ntn_range[1] if (fresh and self.ntn_range) else K
        delta = self._delta(rng, t, r.usable_s, dmax)
        wA, wA_neg = self._wav(row, t), self._wav(row, t + delta)
        extra_d = []                                   # more C1 negatives: same trial, other shifts (>= 0.5 s apart)
        for _ in range(K - 1):
            for _try in range(20):
                d_k = self._delta(rng, t, r.usable_s, dmax)
                if all(abs(d_k - d) >= 0.5 for d in [delta] + extra_d):
                    break
            extra_d.append(d_k)
        wExtra = [self._wav(row, t + d) for d in extra_d]
        for _ in range(Kmax - K):                      # pad to a fixed size for batching; masked out in the loss
            extra_d.append(delta); wExtra.append(wA_neg)

        # ---- interferer B: prefer one for which the SAME other subject s' heard both A and B
        B, cands = None, (self.interferer_candidates(row, t) if self.use_mix else [])
        if cands:
            tier1 = [b for b in cands if any(x != s and A in self.heard[x] for x in self.users[b])]
            tier2 = [b for b in cands if any(x != s for x in self.users[b])]
            B = self._choose(rng, tier1 or tier2 or cands)

        item = dict(delta=torch.tensor(delta, dtype=torch.float32), subject=self.sub_id[s],
                    stim=self.stim_id[A], t_start=torch.tensor(t), row=row, has_mix=B is not None)

        # ---- mixture (identical for (A,B) and (B,A))
        if B is not None:
            wB = self._wav(self.row_of[(s, B)], t)
            rmsA, rmsB = float(np.sqrt((wA ** 2).mean()) + 1e-8), float(np.sqrt((wB ** 2).mean()) + 1e-8)
            nA, nB = (self.audio_rms / rmsA, self.audio_rms / rmsB) if self.audio_rms else (1.0, 1.0)     # power-normalise each source
            gA, gB = mix_gains(rmsA * nA, rmsB * nB, self.stim_id[A], self.stim_id[B], t, self._snr(row), self.seed,
                               rng=vrng if (fresh and self.snr_resample == "visit") else None)
            gA, gB = gA * nA, gB * nB                                    # total gain from the raw window: normalisation x SNR
            wmix = gA * wA + gB * wB
            item.update(audio_int=torch.from_numpy(gB * wB), mixture=torch.from_numpy(wmix),
                        gain_att=gA, gain_int=gB, stim_int=self.stim_id[B])
            wA, wA_neg, wExtra = gA * wA, gA * wA_neg, [gA * w for w in wExtra]
        else:
            nA = self.audio_rms / (float(np.sqrt((wA ** 2).mean())) + 1e-8) if self.audio_rms else 1.0
            wA, wA_neg, wExtra = nA * wA, nA * wA_neg, [nA * w for w in wExtra]
            item.update(audio_int=torch.zeros(self.n_aud_seg), mixture=torch.from_numpy(wA.copy()),
                        gain_att=nA, gain_int=0.0, stim_int=-1)
        item.update(eeg=self._eeg(row, t), audio_pos=torch.from_numpy(wA), audio_neg_time=torch.from_numpy(wA_neg))
        if fresh and self.ntn_range:
            item["time_neg_mask"] = torch.arange(Kmax) < K                    # (Kmax,) real C1 negatives (first = audio_neg_time)
        if extra_d:
            item.update(audio_neg_extra=torch.from_numpy(np.stack(wExtra)), delta_extra=torch.tensor(extra_d, dtype=torch.float32))

        # ---- C2: same subject, other trial = attended B (same t)
        item["has_swap"] = B is not None
        item["row_swap"] = self.row_of[(s, B)] if B is not None else -1
        item["eeg_swap"] = self._eeg(item["row_swap"], t) if B is not None else z()

        # ---- C3: other subjects, same stimulus / time stamps
        pos_users, neg_users = self._subj2_options(s, A, B)
        # visit: a fresh OS-entropy generator, so s' / s'_neg change on every load of this anchor (also repeats within an epoch);
        # the main rng stream (delta, B, ...) is untouched. val/test stay on the seeded rng so their numbers are reproducible.
        srng = np.random.default_rng() if (self.subj_resample == "visit" and self.split == "train") else rng
        sp = None
        if pos_users:
            both = [x for x in pos_users if B is not None and B in self.heard[x]]
            sp = self._choose(srng, both or pos_users)                          # prefer s' who heard A and B
        item["has_subj2"] = sp is not None
        item["row_subj2"] = self.row_of[(sp, A)] if sp is not None else -1
        item["eeg_subj2"] = self._eeg(item["row_subj2"], t) if sp is not None else z()
        item["subject2"] = self.sub_id[sp] if sp is not None else -1

        sn = None
        if neg_users:
            same = sp is not None and sp in neg_users and not self.subj_neg_indep     # default: reuse s' (same subject, other talker)
            sn = sp if same else self._choose(srng, neg_users)
        item["has_subj2_neg"] = sn is not None
        item["row_subj2_neg"] = self.row_of[(sn, B)] if sn is not None else -1
        item["eeg_subj2_neg"] = self._eeg(item["row_subj2_neg"], t) if sn is not None else z()
        item["subject2_neg"] = self.sub_id[sn] if sn is not None else -1

        # ---- C4 (EEG vs EEG): s' in trial A (= eeg_subj2, positive) vs the SAME s' in trial B at the same t (negative). Built from sp
        # directly, so it exists whenever s' heard both A and B, independent of how s'_neg was drawn (subj_neg_independent).
        c4 = sp is not None and B is not None and B in self.heard[sp]
        item["has_c4"] = c4
        item["eeg_c4_neg"] = (item["eeg_subj2_neg"] if sn == sp else self._eeg(self.row_of[(sp, B)], t)) if c4 else z()
        return item


def build_loader(split="train", batch_size=16, num_workers=8, **kw):
    ds = SparrContrastiveDataset(split=split, **kw)
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                          num_workers=num_workers, drop_last=(split == "train"),
                          persistent_workers=num_workers > 0)


class BalancedSampler(Sampler):
    """Joint training: draws `epoch_len` anchors per epoch, picking the dataset group by `weights` and then an anchor uniformly
    inside it WITHOUT replacement (a group is sampled through random permutations, so an anchor is repeated only after the whole
    group has been used, and never within `batch_size * world` positions of itself: no anchor appears twice in one batch, on any
    rank), so a small dataset is not drowned by a big one. Every rank draws the same sequence (seed + epoch) and takes its own
    slice, so it also works under DDP. groups: list of index arrays into the dataset."""
    def __init__(self, groups, weights, epoch_len, rank=0, world=1, seed=0, batch_size=1):
        self.batch_size = batch_size
        self.groups, self.rank, self.world, self.seed, self.epoch = [np.asarray(g) for g in groups], rank, world, seed, 0
        w = np.asarray(weights, dtype=float)
        self.p = w / w.sum()
        self.n = int(epoch_len) // world * world

    def set_epoch(self, e):
        self.epoch = int(e)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        which = rng.choice(len(self.groups), size=self.n, p=self.p)
        idx = np.empty(self.n, dtype=np.int64)
        for k, g in enumerate(self.groups):
            m = which == k
            idx[m] = self._stream(g, int(m.sum()), rng)
        return iter(idx[self.rank::self.world].tolist())

    def _stream(self, g, n, rng):
        """n anchors of group g: concatenated random permutations of g (no repeat inside a permutation). Where one permutation
        meets the next, an anchor that would land within `w` positions of its previous occurrence is swapped with a later one, so
        the group's own stream never repeats an anchor closer than w = batch_size * world / p_group positions >= the batch span."""
        if n == 0:
            return np.empty(0, dtype=np.int64)
        w = min(self.batch_size * self.world, max(len(g) - 1, 1))          # distinct anchors needed between two occurrences
        out, prev = [], None
        while sum(len(o) for o in out) < n:
            p = g[rng.permutation(len(g))]
            if prev is not None and len(g) > 2 * w:
                bad = np.isin(p[:w], prev[-w:])                            # would repeat within w positions of the previous pass
                if bad.any():
                    tail = set(prev[-w:].tolist())
                    for i in np.flatnonzero(bad):
                        j = int(rng.integers(w, len(p)))                   # swap with an element far from the boundary
                        while p[j] in tail:                                # ... that is not itself in the previous pass's tail
                            j = int(rng.integers(w, len(p)))
                        p[i], p[j] = p[j], p[i]
            out.append(p); prev = p
        return np.concatenate(out)[:n]

    def __len__(self):
        return self.n // self.world
