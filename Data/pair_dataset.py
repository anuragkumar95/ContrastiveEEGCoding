"""
Contrastive-pair dataset: one anchor -> three groups of mutually-negative windows (C1, C2, C4; C3 was removed).

An anchor is one EEG window of subject s listening to stimulus A at time t (plus, when a mixture exists, an interferer B).

  group  members of an anchor's group                                   negatives (members are negatives of each other)
  -----  ------------------------------------------------------------  ---------------------------------------------------
  C1     same subject s, same trial, times t, t+d_1 .. t+d_5            time shift    (5): EEG_s(t_k) vs audio_A(t_k)
  C2     same subject s, same time t, stimuli A, X_1 .. X_5             attention     (<= 5): EEG_s(X_k) vs audio_Xk(t)
  C4     TRIPLETS: anchor EEG_s(A, t); +ve_k (k = 1..5): EEG of another subject x_k on the SAME trial A at t; -ve_k: EEG of the same
         subject x_k on a DIFFERENT trial X_k at t (X_1 = the interferer B when x_k heard it)  -> triplet loss, see model/contrastive_loss.py

Every anchor carries its own group of up to 6 (x_k, y_k) pairs; member 0 is the anchor's own pair. The diagonal pairs are positives, the
off-diagonal pairs negatives, so the members are negatives of each other and each anchor gets its own symmetric InfoNCE over its 6 x 6
similarity matrix (rows: x as anchor, columns: y as anchor). The loss of a task is the mean over the B anchors. In C1 the only factor that
changes between members is the time shift; shifted members are drawn >= delta_range[0] from the anchor and >= delta_neg_gap_s from each other, and pairs that still end up closer are masked.

X_1 is the interferer B (EEG recorded while attending the interferer of the anchor's mixture) whenever the subject(s) heard it; s' is
chosen among those who heard both A and B when possible, so this hardest negative is nearly always present. The others are random. A subject only has 3-12 trials, so a group can have fewer than 5
stimulus negatives; missing members are zero-padded and flagged invalid.

Preprocessing is unchanged from contrastive_dataset.py: EEG z-scored with the train per-channel statistics of its dataset;
audio resampled to the output rate, every source power-normalised to `audio_rms`, mixture gains from a seeded SNR
(mix_gains). The attended audio is gain-scaled (audio_pos); the interferer component is audio_int; time-shifted audio gets
the same gain as audio_pos. Audio of other stimuli (C2) is rescaled to the RMS of audio_pos so loudness is no cue.

The DataLoader (collate) returns one dict per batch with c1..c4 entries (see `collate`), plus subject / stim / row /
t_start / has_mix / audio_int. Train: negatives are redrawn at every load. Val/test: seeded by the anchor index.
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


class PairDataset(Dataset):
    def __init__(self, map_csv="joint_trial_map.csv", split="train", seg_s=5.0, hop_s=5.0,
                 delta_range=(1.0, 5.0), delta_neg_gap_s=None, n_time_negs=5, n_stim_negs=5, n_triplets=5,
                 use_mixture=True, snr_db=(0.0, 0.0), require_diff_speaker=True, audio_rms=0.05,
                 eeg_norm="global", jitter="none", split_by="map", split_fracs=(0.8, 0.1, 0.1), split_seed=0,
                 seed=0, dataset_filter=None, ch_drop_p=0.0, ch_drop_range=(4, 8)):
        """ch_drop_p / ch_drop_range: train only; with probability ch_drop_p each loaded EEG window has k ~ U{lo..hi} random channels
        zeroed (after normalisation, so = the channel mean), drawn independently per window.
        hop_s / snr_db: a number / [lo, hi], or a dict {dataset name: ...} for a joint map (column `dataset`).
        split_by "map" uses the map's `split` column: the train split only looks partners up among train rows, val among all.
        delta_range [min, max]: C1 time shift of every negative, the same in every split and for every dataset. dataset_filter: dataset names kept as anchors."""
        m = pd.read_csv(map_csv)
        if "partner" in m.columns:
            m["partner"] = m["partner"].fillna("")
        assert m.eeg_sr.nunique() == 1
        assert split_by in ("map", "stim", "subject"), split_by
        self.split, self.split_by, self.seed, self.jitter = split, split_by, seed, jitter
        self.ch_drop_p, self.ch_drop_range = float(ch_drop_p) if split == "train" else 0.0, tuple(ch_drop_range)
        self.eeg_sr, self.audio_sr = int(m.eeg_sr[0]), int(m.audio_sr.max())       # recordings at a lower audio rate are resampled up
        self.seg_s, self.hop_s, self.dmin, self.dmax = seg_s, hop_s, float(delta_range[0]), float(delta_range[1])
        assert 0 < self.dmin <= self.dmax, f"delta_range must be [min, max] with 0 < min <= max, got {delta_range}"
        self.dgap = float(delta_neg_gap_s) if delta_neg_gap_s else self.dmin      # min gap between two C1 negatives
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
        self._index_recordings()
        self._build_anchors(dataset_filter)

    # ------------------------------------------------------------------ setup
    def _select_rows(self, m, split, split_by, fracs, seed):
        """self.m = rows of this split; self._allowed = rows a partner may come from."""
        if split_by == "map":
            assert "split" in m.columns, "split_by: map needs a `split` column (build_joint_map.py)"
            self.m = m.reset_index(drop=True)
            self._in_split = (self.m.split == split).to_numpy()
            self._allowed = (self.m.split == "train").to_numpy() if split == "train" else np.ones(len(self.m), bool)
            return
        if split_by == "stim":                            # held-out trials; every subject appears in every split
            u = split_unit(m)
            self.m = m[m[u].isin(split_stims(m[u].unique(), fracs, seed)[split])].reset_index(drop=True)
        else:                                             # held-out subjects
            self.m = m[m.subject.isin(split_subjects(m.subject.unique(), fracs, seed)[split])].reset_index(drop=True)
        self._in_split = self._allowed = np.ones(len(self.m), bool)

    def _index_recordings(self):
        """Lookups restricted to the allowed rows: who heard what, and which row is (subject, stimulus)."""
        self.by_stim, self.by_sub, self.row_of = {}, {}, {}
        for i, r in enumerate(self.m.itertuples()):
            if self._allowed[i]:
                self.by_stim.setdefault(r.stim, []).append(i)
                self.by_sub.setdefault(r.subject, []).append(i)
                self.row_of[(r.subject, r.stim)] = i
        self.heard = {s: {self.m.stim[i] for i in rows} for s, rows in self.by_sub.items()}
        self.users = {a: {self.m.subject[i] for i in rows} for a, rows in self.by_stim.items()}

    def _build_anchors(self, dataset_filter):
        """anchors = (row, slot start in s): consecutive slots of `hop` seconds in every usable trial. Room is kept for time shifts."""
        keep, self.anchors = (set(dataset_filter) if dataset_filter else None), []
        for i, r in enumerate(self.m.itertuples()):
            if r.usable_s < self.seg_s + 2 * self.dmin or not self._in_split[i] or (keep and r.dataset not in keep):
                continue
            hop = self._hop(i)
            self.anchors += [(i, j * hop) for j in range(int((r.usable_s - self.seg_s) // hop) + 1)]
        self.subjects = sorted({self.m.subject[i] for i, _ in self.anchors})

    def _hop(self, row):
        return self.hop_s[self.m.dataset[row]] if isinstance(self.hop_s, dict) else self.hop_s

    def _snr(self, row):
        return tuple(self.snr_db[self.m.dataset[row]]) if isinstance(self.snr_db, dict) else self.snr_db

    def set_epoch(self, e):
        self._epoch.value = int(e)

    def __len__(self):
        return len(self.anchors)

    # ------------------------------------------------------------------ signal loading (preprocessing)
    def _eeg(self, row, t):
        """(T, 64) EEG window starting at t seconds, normalised."""
        a = int(round(t * self.eeg_sr))
        x = np.load(self.m.eeg_path[row], mmap_mode="r")[:, a:a + self.n_eeg_seg]
        x = np.ascontiguousarray(x.T, dtype=np.float32)
        if self.eeg_norm == "window":
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        elif self.eeg_norm == "global":
            mu, sd = self._eeg_stats[self.m.dataset[row] if "dataset" in self.m.columns else "all"]
            x = (x - mu) / (sd + 1e-8)
        if self.ch_drop_p > 0:                            # channel dropout (train only): fresh OS-entropy draw per window
            r = np.random.default_rng()
            if r.random() < self.ch_drop_p:
                x[:, r.choice(x.shape[1], size=int(r.integers(self.ch_drop_range[0], self.ch_drop_range[1] + 1)), replace=False)] = 0.0
        return torch.from_numpy(x)

    def _wav(self, row, t):
        """(n_aud_seg,) audio window starting at t seconds, resampled to the output rate."""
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
        return float(np.sqrt((x ** 2).mean()) + 1e-8)

    # ------------------------------------------------------------------ choosing the pairs
    def _rng(self, idx):
        """Train: fresh entropy at every load (new negatives each visit). Val/test: seeded, so the numbers are reproducible."""
        return np.random.default_rng() if self.split == "train" else np.random.default_rng([self.seed, idx])

    def _start(self, row, slot, rng):
        """Window start in the slot. jitter none: slot edge (val) | trial: one random phase per trial per epoch, so windows of an
        epoch do not overlap | window: an independent random start in every slot. Snapped to the EEG sample grid."""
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
        """Time shift with dmin <= |delta| <= dmax whose window stays inside the trial; on the audio sample grid."""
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
        r = self.row_of.get((subject, stim))
        return r is not None and self.m.usable_s[r] >= t + self.seg_s

    def _stimuli_at(self, subject, t):
        """Stimuli this subject heard (allowed rows) whose recording still has a full window at t."""
        return {a for a in self.heard.get(subject, ()) if self._long_enough(subject, a, t)}

    def interferer_candidates(self, row, t):
        """Interferers B for this anchor, heard by the same subject in another trial and long enough at t.
        Synthetic mixtures: any other stimulus (of another speaker when require_diff_speaker). Real mixtures (`partner` column,
        KUL): only the other talker of the same recorded mixture."""
        s, A = self.m.subject[row], self.m.stim[row]
        if "partner" in self.m.columns and self.m.partner[row] != "":
            pool = [self.m.partner[row]]
        else:
            pool = [B for B in self.heard[s] if B != A and (not self.diff_spk or self.spk[B] != self.spk[A])]
        return [B for B in pool if (s, B) in self.row_of and self.m.usable_s[self.row_of[(s, B)]] >= t + self.seg_s]

    def _pick_interferer(self, rng, row, t):
        """Prefer a B that some other subject heard together with A (so C4 can use it); None when there is no mixture."""
        cands = self.interferer_candidates(row, t) if self.use_mix else []
        if not cands:
            return None
        s, A = self.m.subject[row], self.m.stim[row]
        shared = [b for b in cands if any(x != s and A in self.heard[x] for x in self.users[b])]
        pool = shared or cands
        return pool[rng.integers(len(pool))]

    def _pick_other_subject(self, rng, s, A, B, t):
        """s' != s who heard A. When there is an interferer B, s' is taken from those who also heard B (long enough at t), so the
        EEG of s' attending the interferer is always one of the C4 negatives; if nobody did, from all who heard A.
        Among up to 8 random candidates the one sharing the most other stimuli with s is taken."""
        pool = [x for x in self.users[A] if x != s and self._long_enough(x, A, t)]
        if B is not None:
            pool = [x for x in pool if self._long_enough(x, B, t)] or pool
        if not pool:
            return None
        mine = self._stimuli_at(s, t) - {A}
        tries = [pool[i] for i in rng.permutation(len(pool))[:8]]
        return max(tries, key=lambda x: len(mine & self._stimuli_at(x, t)))

    def _pick_stimuli(self, rng, s, sp, A, B, t):
        """[A, X_1 .. X_k], k <= n_stim_negs: other stimuli with a full window at t that s (and s', if any) heard; B first."""
        ok = self._stimuli_at(s, t) - {A}
        if sp is not None:
            ok &= self._stimuli_at(sp, t)
        first = [B] if B in ok else []
        rest = sorted(ok - set(first))
        rest = [rest[i] for i in rng.permutation(len(rest))]
        return [A] + (first + rest)[:self.n_stim_negs]

    # ------------------------------------------------------------------ the groups
    def _attended_audio(self, row, t, A, B):
        """(raw attended window, gain applied to it, gain-scaled interferer component). audio_pos = gain * window."""
        s = self.m.subject[row]
        wA = self._wav(row, t)
        rmsA = self._rms(wA)
        nA = self.audio_rms / rmsA if self.audio_rms else 1.0               # power-normalise
        if B is None:
            return wA, nA, np.zeros(self.n_aud_seg, np.float32)
        wB = self._wav(self.row_of[(s, B)], t)
        rmsB = self._rms(wB)
        nB = self.audio_rms / rmsB if self.audio_rms else 1.0
        gA, gB = mix_gains(rmsA * nA, rmsB * nB, self.stim_id[A], self.stim_id[B], t, self._snr(row), self.seed)
        return wA, float(gA * nA), (gB * nB * wB).astype(np.float32)

    def _spaced_shifts(self, rng, t, usable, dmax):
        """Shifts of the C1 negatives (s, relative to the anchor): dmin <= |shift| <= dmax, the window inside the trial, and ANY TWO
        shifts at least dgap apart, by construction (no rejection): choose how many fall on the earlier / later side (within what each
        side can hold at that spacing), then draw that many sorted points per side with gap >= dgap. Returns fewer than n_time_negs
        shifts when the trial / dmax leave no room for more at this spacing (the caller pads and masks the rest)."""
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
        """C1: member 0 = the anchor window, members 1..n_time_negs = the same trial at other times (EEG and audio). Every negative is
        >= delta_range[0] (and <= delta_range[1]) from the anchor and any two negatives are >= delta_neg_gap_s apart (_spaced_shifts). When fewer than
        n_time_negs fit, the extra members repeat a valid negative and are masked out of every pair (`ok`)."""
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
        return eeg, audio, ok, delta

    def _stimulus_group(self, s, sp, stims, t, audio_pos, load_sp=True):
        """C2 / C4: members = stimuli [A, X_1 ..] at time t. Returns EEG of s, EEG of s', audio, and validity flags (zero-padded)."""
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
        """C4: up to n_triplets (+ve, -ve) EEG pairs for the anchor EEG_s(A, t). +ve_k: another subject x_k != s who heard the same trial A,
        window at the same t. -ve_k: the SAME subject x_k at the same t on a different trial X_k != A (the interferer B for k = 1 when x_k heard
        it, else random). Subjects who also heard B come first. A pair whose subject heard nothing else at t is dropped (zero-padded, invalid)."""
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
        row, slot = self.anchors[idx]
        rng = self._rng(idx)
        t = self._start(row, slot, rng)
        s, A = self.m.subject[row], self.m.stim[row]
        B = self._pick_interferer(rng, row, t)
        sp = self._pick_other_subject(rng, s, A, B, t)
        stims = self._pick_stimuli(rng, s, sp, A, B, t)

        wA, gain, audio_int = self._attended_audio(row, t, A, B)
        audio_pos = (gain * wA).astype(np.float32)
        time_eeg, time_audio, time_ok, time_delta = self._time_group(rng, row, t, gain, wA)
        stim_eeg_s, stim_eeg_sp, stim_audio, ok_s, ok_sp = self._stimulus_group(s, sp, stims, t, audio_pos, load_sp=False)   # s' EEG no longer used
        trip_eeg_p, trip_eeg_n, trip_sub, trip_ok = self._triplet_group(rng, s, A, t, B)
        return dict(subject=self.sub_id[s], subject2=self.sub_id[sp] if sp is not None else -1, stim=self.stim_id[A],
                    row=row, t_start=torch.tensor(t), has_mix=B is not None, audio_int=torch.from_numpy(audio_int),
                    int_stim=self.stim_id.get(B, -2) if B is not None else -1,        # stimulus id of the interferer (-1: no mixture); for C3 false-negative masks
                    time_eeg=time_eeg, time_audio=time_audio, time_ok=time_ok, time_delta=time_delta,
                    stim_eeg_s=stim_eeg_s, stim_eeg_sp=stim_eeg_sp, stim_audio=stim_audio, stim_ok_s=ok_s, stim_ok_sp=ok_sp,
                    trip_eeg_p=trip_eeg_p, trip_eeg_n=trip_eeg_n, trip_sub=trip_sub, trip_ok=trip_ok)

    # ------------------------------------------------------------------ batching
    @staticmethod
    def collate(items):
        """B items -> {c1..c4}: B anchors, each with its own group of mutually-negative windows, + per-anchor metadata.
          c1: eeg (B,6,T,64)  audio (B,6,N)  ok (B,6,6) negative-pair mask   subject (B,)       member 0 = the anchor, 1..5 = time shifts
          c2: eeg (B,6,T,64) of s on [A, X_1..X_5]   audio (B,6,N)   valid (B,6)   subject (B,)
          c4: eeg_a (B,T,64) anchor | eeg_p, eeg_n (B,P,T,64) +ves (other subjects, same trial) / -ves (same subjects, other trial) | subject_a (B,), subject_p (B,P) (= the -ve's subject too) | valid (B,P)
        c2 / c4 share the anchor EEG tensor (no copy). (C3, the other-subject EEG vs audio term, was removed.)"""
        b = default_collate(items)
        return dict(
            subject=b["subject"], stim=b["stim"], row=b["row"], t_start=b["t_start"], has_mix=b["has_mix"], audio_int=b["audio_int"], int_stim=b["int_stim"],
            c1=dict(eeg=b["time_eeg"], audio=b["time_audio"], ok=b["time_ok"], subject=b["subject"], delta=b["time_delta"]),
            c2=dict(eeg=b["stim_eeg_s"], audio=b["stim_audio"], valid=b["stim_ok_s"], subject=b["subject"]),
            c4=dict(eeg_a=b["stim_eeg_s"][:, 0], eeg_p=b["trip_eeg_p"], eeg_n=b["trip_eeg_n"], valid=b["trip_ok"],
                    subject_a=b["subject"], subject_p=b["trip_sub"]))
