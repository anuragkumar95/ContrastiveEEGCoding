"""
Target-speaker-extraction dataset. Reads the SAME trial map as the contrastive stage (joint_trial_map_final.csv, `split` column:
train / val / test; one held-out recording per subject and split) and yields what the TSE trainer needs, nothing else (no negatives).

An item = one window of `seg_s` seconds of one recording: subject s listening to stimulus A starting at t.
  eeg        (T, 64)   EEG of s while listening to A (attended)                           normalised like the contrastive stage
  eeg_swap   (T, 64)   EEG of s while listening to the interferer B at the same t        (NOT used in training any more; eval_tse.py's 'swap' control: same mixture, other EEG)
  mixture    (N,)      audio_pos + audio_int, every source power-normalised to `audio_rms`, gains from a seeded SNR (mix_gains)
  audio_pos  (N,)      attended source as it sits in the mixture (target of `eeg`)
  audio_int  (N,)      interferer as it sits in the mixture (the competing source; target of `eeg_swap`)
  subject (global id), stim, t_start, row, has_mix, has_swap (= has_mix: B is always one of s's own trials)
Interferer B: KUL = the other talker of the same recorded mixture (`partner` column); SparrKULee = another stimulus the subject heard, of
another speaker. Splits: the map's own column. A train item only draws B from train recordings; val / test items from every recording.
Windows ("anchors") = consecutive slots of `hop_s` in every recording of the split. Train: random phase per (trial, epoch) so epochs see
different windows (jitter); val / test: slot edges and a seeded B, so numbers are reproducible.
EEG perturbation (train only, as in the contrastive PairDataset): with probability `swap_p` the item's EEG (eeg AND eeg_swap, one coin per
item) is hemisphere-mirrored (left <-> right BioSemi-64 electrodes, midline fixed); THEN, independently per EEG window, with probability
`ch_drop_p` k ~ U{ch_drop_range} random channels are zeroed (= the channel mean after normalisation). Mirror first, drop second.
Default collation (torch default_collate) is enough: every field is a fixed-size tensor / scalar.
"""
import math
import multiprocessing as mp

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from Data import eeg_stats
from Data.contrastive_dataset import mix_gains
from Data.pair_dataset import MIRROR


N_CH = 64


NEG_KINDS = ("zeros", "noise", "unpaired_locked", "unpaired_shifted")      # the negative kinds, see TSEDataset(n_negs=...): the first two are synthetic EEG, the last two real EEG of another trial


class TSEDataset(Dataset):
    def __init__(self, map_csv="Data/joint_trial_map_final.csv", split="train", seg_s=5.0, hop_s=5.0, snr_db=(0.0, 0.0),
                 audio_rms=0.05, eeg_norm="global", require_diff_speaker=True, jitter=True, seed=0, dataset_filter=None,
                 swap_p=0.0, ch_drop_p=0.0, ch_drop_range=(1, 8), unpaired=False, eval_mode=False, n_negs=0, audio_sr=None, eeg_sr=None, int_swap_p=0.0, int_swap_diff_spk=False):
        """audio_sr: output rate (Hz) of mixture / audio_pos / audio_int, int (None = the highest rate in the map; NeuroSpex: 8000). All audio is raw waveform.
        eeg_sr: output rate (Hz) of the EEG windows, int (None = the map's own rate, no resampling; M3ANet baseline: 64 or 128). A window is read at the map's rate and resampled (polyphase) to this rate.
        n_negs (train, not eval_mode): every item carries `eeg_negs` (K, T, 64), `sub_negs` (K,), `neg_kind` (K,) with K = n_negs NEGATIVE EEG windows, all drawn by ONE call (`_negatives`).
        Each negative independently picks, with equal probability, zeros | gaussian noise N(0, 1) | an UNPAIRED real EEG window; an unpaired window is 'locked' (the audio window's own start t, from any recording of the same split and any dataset whose stimulus is neither A nor B) or 'shifted' (the same
        recording, a different time stamp, >= seg_s away), 50 / 50 (see `_other_donor`). neg_kind holds the kind drawn
        (index in NEG_KINDS). With n_negs the single `eeg_unp` is NOT produced (the unpaired rows come from eeg_negs).
        unpaired: every item also carries `eeg_unp` / `subject_unp`, one unpaired EEG window (locked or shifted, 50 / 50, see `_other_donor`): the triplet (mixture, eeg, eeg_unp)
        of the 'sisdr+pair_ce' loss.
        int_swap_p (train, not eval_mode): chance that the interferer of an item is REPLACED by a random other stimulus the subject heard (any stimulus except the attended one, so also the other talker of the real mixture;
        a real KUL mixture otherwise only has its partner), TRUST-TSE style mixture augmentation; 0 = off. int_swap_diff_spk: the replacement must be of another speaker than the attended stimulus (False: any speaker).
        hop_s / snr_db: a number / [lo, hi], or a dict {dataset name: ...} for a joint map. dataset_filter: dataset names kept as anchors."""
        m = pd.read_csv(map_csv)
        assert "split" in m.columns, "the map needs a `split` column (joint_trial_map_final.csv)"
        assert split in set(m.split), f"map has no '{split}' rows"
        assert m.eeg_sr.nunique() == 1
        self.m = m.assign(partner=m["partner"].fillna("") if "partner" in m.columns else "").reset_index(drop=True)
        self.split, self.seg_s, self.hop_s, self.seed = split, float(seg_s), hop_s, seed
        self.eval_mode = bool(eval_mode)                           # train rows evaluated like val / test: slot edges, no swap / channel dropout, seeded interferer + unpaired donors (comparable to val / test metrics)
        self.snr_db = snr_db if isinstance(snr_db, dict) else tuple(snr_db)
        self.audio_rms, self.eeg_norm, self.diff_spk = float(audio_rms), eeg_norm, require_diff_speaker
        self.jitter = bool(jitter) and split == "train" and not self.eval_mode
        self.swap_p = float(swap_p) if (split == "train" and not self.eval_mode) else 0.0                 # EEG perturbations: train only
        self.ch_drop_p, self.ch_drop_range = (float(ch_drop_p) if (split == "train" and not self.eval_mode) else 0.0), tuple(ch_drop_range)
        self.int_swap_p = float(int_swap_p) if (split == "train" and not self.eval_mode) else 0.0      # interferer replacement: train only
        self.int_swap_diff_spk = bool(int_swap_diff_spk)
        self._flip = False                                  # set per item in __getitem__ (a DataLoader worker handles one item at a time)
        self.native_eeg_sr = int(self.m.eeg_sr[0])                                     # rate of the EEG files
        self.eeg_sr, self.audio_sr = int(eeg_sr or self.native_eeg_sr), int(audio_sr or self.m.audio_sr.max())     # OUTPUT rates (eeg_sr: None = native)
        self.n_eeg_seg, self.n_aud_seg = int(round(seg_s * self.eeg_sr)), int(round(seg_s * self.audio_sr))
        self.n_eeg_nat = int(round(seg_s * self.native_eeg_sr))                         # samples of a window in the EEG files
        self._epoch = mp.Value("i", 0)
        if eeg_norm == "global":                           # train-recording mean / std per dataset, applied to every split
            self._eeg_stats = eeg_stats.load_or_compute(map_csv)

        in_split = (self.m.split == split).to_numpy()
        allowed = (self.m.split == "train").to_numpy() if split == "train" else np.ones(len(self.m), bool)
        self.sub_id = {s: i for i, s in enumerate(sorted(self.m.subject.unique()))}      # global ids, identical in every split
        self.stim_id = {s: i for i, s in enumerate(sorted(self.m.stim.unique()))}
        self.n_subjects = len(self.sub_id)
        self.spk = dict(zip(self.m.stim, self.m.speaker))
        self.row_of, self.heard = {}, {}                   # (subject, stim) -> row, subject -> stimuli; restricted to the allowed rows
        for i, r in enumerate(self.m.itertuples()):
            if allowed[i]:
                self.row_of[(r.subject, r.stim)] = i
                self.heard.setdefault(r.subject, set()).add(r.stim)
        keep = set(dataset_filter) if dataset_filter else None
        self.anchors = []                                  # (row, slot start in s)
        for i, r in enumerate(self.m.itertuples()):
            if not in_split[i] or r.usable_s < self.seg_s or (keep and r.dataset not in keep):
                continue
            hop = self._hop(i)
            self.anchors += [(i, j * hop) for j in range(int((r.usable_s - self.seg_s) // hop) + 1)]
        self.subjects = sorted({self.m.subject[i] for i, _ in self.anchors})
        self._donor_rows = np.flatnonzero(in_split & (self.m.usable_s.to_numpy() >= self.seg_s))      # recordings of THIS split (any dataset, not only the anchors' dataset): the locked unpaired donors
        self.unpaired = bool(unpaired)
        self.n_negs = int(n_negs) if (split == "train" and not self.eval_mode) else 0

    # ------------------------------------------------------------------ setup helpers
    def _hop(self, row):
        return self.hop_s[self.m.dataset[row]] if isinstance(self.hop_s, dict) else self.hop_s

    def _snr(self, row):
        return tuple(self.snr_db[self.m.dataset[row]]) if isinstance(self.snr_db, dict) else self.snr_db

    def set_epoch(self, e):
        self._epoch.value = int(e)

    def __len__(self):
        return len(self.anchors)

    # ------------------------------------------------------------------ signals
    def _eeg(self, row, t):
        """(T, 64) EEG window starting at t seconds, normalised, at the output rate eeg_sr (T = n_eeg_seg)."""
        a = int(round(t * self.native_eeg_sr))
        x = np.load(self.m.eeg_path[row], mmap_mode="r")[:, a:a + self.n_eeg_nat]
        x = np.ascontiguousarray(x.T, dtype=np.float32)
        if self.eeg_norm == "window":
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        elif self.eeg_norm == "global":
            mu, sd = self._eeg_stats[self.m.dataset[row] if "dataset" in self.m.columns else "all"]
            x = (x - mu) / (sd + 1e-8)
        if self._flip:                                      # 1) left <-> right hemisphere (after normalisation)
            x = np.ascontiguousarray(x[:, MIRROR])
        if self.ch_drop_p > 0:                              # 2) channel dropout, after the mirror: fresh OS-entropy draw per window
            r = np.random.default_rng()
            if r.random() < self.ch_drop_p:
                x[:, r.choice(x.shape[1], size=int(r.integers(self.ch_drop_range[0], self.ch_drop_range[1] + 1)), replace=False)] = 0.0
        if self.eeg_sr != self.native_eeg_sr:               # 3) resample to the output rate (after normalisation / mirror / dropout, so the zeroed channels stay zero)
            g = math.gcd(self.eeg_sr, self.native_eeg_sr)
            x = resample_poly(x, self.eeg_sr // g, self.native_eeg_sr // g, axis=0).astype(np.float32)
            x = np.ascontiguousarray(x[:self.n_eeg_seg] if len(x) >= self.n_eeg_seg else np.pad(x, ((0, self.n_eeg_seg - len(x)), (0, 0))))
        return torch.from_numpy(x)

    def _wav(self, row, t):
        """(n_aud_seg,) audio window starting at t seconds, resampled to the output rate."""
        sr = int(self.m.audio_sr[row])
        n = int(round(self.seg_s * sr))
        x, _ = sf.read(self.m.wav_path[row], start=int(round(t * sr)), frames=n, dtype="float32")
        assert len(x) == n
        if sr != self.audio_sr:
            g = math.gcd(self.audio_sr, sr)
            x = resample_poly(x, self.audio_sr // g, sr // g).astype(np.float32)
        assert len(x) == self.n_aud_seg, (len(x), self.n_aud_seg)
        return x

    # ------------------------------------------------------------------ interferer
    def interferer_candidates(self, row, t, any_stim=False):
        """Interferers B for this window: heard by the same subject (allowed rows), long enough at t. Real mixtures (`partner` column, KUL):
        only the other talker of the same recording; otherwise any other stimulus (of another speaker when require_diff_speaker).
        any_stim (the interferer replacement, int_swap_p): any stimulus the subject heard except the attended one, also for a real mixture (of another speaker only when int_swap_diff_spk)."""
        s, A = self.m.subject[row], self.m.stim[row]
        if self.m.partner[row] != "" and not any_stim:
            pool = [self.m.partner[row]]
        else:
            diff = self.int_swap_diff_spk if any_stim else self.diff_spk
            pool = [B for B in self.heard.get(s, ()) if B != A and (not diff or self.spk[B] != self.spk[A])]
        return sorted(B for B in pool if (s, B) in self.row_of and self.m.usable_s[self.row_of[(s, B)]] >= t + self.seg_s)

    def _other_donor(self, rng, row, t, B, locked=None):
        """(recording row, start time, locked) of a real EEG window that is NOT paired with the input window (recording `row`, attended stimulus A, interferer B, start t). Two kinds, a fair coin
        when locked is None:
          locked = True : the SAME time stamp (start t) from another trial: ANY recording of the CURRENT split (val windows only get val donors, test test, train train), of ANY dataset (so the
                          SparrKULee recordings of that split count even when the evaluated dataset is KUL), any subject, whose stimulus is neither A nor B (so never the input trial, its swapped
                          trial i +- 4, or another subject's recording of either). Needs t + seg of usable EEG there, else it falls back to a shifted donor.
          locked = False: the SAME recording (same subject, same trial) at a different time stamp, at least one window (seg_s) away from t so the two 5 s windows never overlap."""
        if locked is None:
            locked = bool(rng.random() < 0.5)
        use, seg, A = self.m.usable_s, self.seg_s, self.m.stim[row]
        if locked:
            for _ in range(500):
                r = int(self._donor_rows[int(rng.integers(len(self._donor_rows)))])
                if self.m.stim[r] not in (A, B) and use[r] >= t + seg:
                    return r, t, True
        spans = [(lo, hi) for lo, hi in ((0.0, t - seg), (t + seg, use[row] - seg)) if hi >= lo]       # starts >= seg before / after t, window inside the usable EEG
        if not spans:
            raise RuntimeError(f"no unpaired EEG window for recording {row} at t = {t:.2f} s (usable {use[row]:.1f} s)")
        w = np.array([hi - lo for lo, hi in spans])
        lo, hi = spans[int(rng.choice(len(spans), p=w / w.sum())) if w.sum() > 0 else 0]
        return row, float(rng.uniform(lo, hi)), False

    def _negatives(self, rng, row, t, s, B):
        """(eeg_negs (K, T, 64), sub_negs (K,), neg_kind (K,)), K = n_negs: the single sampling call. Per negative: zeros | noise | unpaired real EEG (locked or free), equal probability."""
        eegs, subs, kinds = [], [], []
        for _ in range(self.n_negs):
            c = int(rng.integers(3))                                  # 0 zeros, 1 noise, 2 unpaired real EEG
            if c == 0:
                eegs.append(torch.zeros(self.n_eeg_seg, N_CH)); subs.append(self.sub_id[s]); kinds.append(NEG_KINDS.index("zeros"))
            elif c == 1:
                eegs.append(torch.from_numpy(rng.standard_normal((self.n_eeg_seg, N_CH)).astype(np.float32))); subs.append(self.sub_id[s]); kinds.append(NEG_KINDS.index("noise"))
            else:
                r, t_u, locked = self._other_donor(rng, row, t, B)
                eegs.append(self._eeg(r, t_u)); subs.append(self.sub_id[self.m.subject[r]]); kinds.append(NEG_KINDS.index("unpaired_locked" if locked else "unpaired_shifted"))
        return torch.stack(eegs), torch.tensor(subs, dtype=torch.long), torch.tensor(kinds, dtype=torch.long)

    def _start(self, row, slot):
        """Window start: the slot edge (val / test), or a random phase per (trial, epoch) inside the slot (train), on the EEG sample grid."""
        if not self.jitter:
            return float(slot)
        phase = np.random.default_rng([self.seed, self._epoch.value, 1, row]).uniform(0, self._hop(row))
        t = np.floor((slot + phase) * self.native_eeg_sr) / self.native_eeg_sr           # window starts sit on the EEG files' sample grid
        t = min(t, np.floor((self.m.usable_s[row] - self.seg_s) * self.native_eeg_sr) / self.native_eeg_sr)
        return max(float(slot), float(t))

    # ------------------------------------------------------------------ item
    def __getitem__(self, idx):
        row, slot = self.anchors[idx]
        rng = np.random.default_rng() if (self.split == "train" and not self.eval_mode) else np.random.default_rng([self.seed, idx])
        t = self._start(row, slot)
        self._flip = self.swap_p > 0 and np.random.default_rng().random() < self.swap_p      # one coin per item, shared by eeg and eeg_swap
        s, A = self.m.subject[row], self.m.stim[row]
        cands = self.interferer_candidates(row, t)
        B = cands[int(rng.integers(len(cands)))] if cands else None
        if self.int_swap_p > 0 and B is not None and rng.random() < self.int_swap_p:        # replace the interferer by a random other stimulus (never the attended one)
            sw = self.interferer_candidates(row, t, any_stim=True)
            if sw:
                B = sw[int(rng.integers(len(sw)))]

        wA = self._wav(row, t)
        nA = self.audio_rms / (float(np.sqrt((wA ** 2).mean())) + 1e-8) if self.audio_rms else 1.0     # power-normalise
        item = dict(subject=self.sub_id[s], stim=self.stim_id[A], t_start=torch.tensor(t), row=row, has_mix=B is not None,
                    has_swap=B is not None, eeg=self._eeg(row, t))
        if self.n_negs:                                               # K negatives per anchor (train): zeros | noise | unpaired real EEG (time-locked or not), equal probability each
            item["eeg_negs"], item["sub_negs"], item["neg_kind"] = self._negatives(rng, row, t, s, B)
        elif self.unpaired:                                           # triplet (mixture, eeg, eeg_unp): the unpaired EEG is locked (same time stamp, another stimulus, same split, any dataset) or shifted (same recording, another time), see _other_donor
            r, t_u, _ = self._other_donor(rng, row, t, B)
            item["eeg_unp"], item["subject_unp"] = self._eeg(r, t_u), self.sub_id[self.m.subject[r]]
        if B is None:                                      # no interferer: the "mixture" is the target (the trainer masks it out)
            pos = (nA * wA).astype(np.float32)
            item.update(audio_pos=torch.from_numpy(pos), audio_int=torch.zeros(self.n_aud_seg), mixture=torch.from_numpy(pos.copy()),
                        eeg_swap=torch.zeros(self.n_eeg_seg, N_CH))
            return item
        rowB = self.row_of[(s, B)]
        wB = self._wav(rowB, t)
        nB = self.audio_rms / (float(np.sqrt((wB ** 2).mean())) + 1e-8) if self.audio_rms else 1.0
        gA, gB = mix_gains(float(np.sqrt((wA ** 2).mean()) + 1e-8) * nA, float(np.sqrt((wB ** 2).mean()) + 1e-8) * nB,
                           self.stim_id[A], self.stim_id[B], t, self._snr(row), self.seed)      # same mixture whichever talker is attended
        pos, itf = ((gA * nA) * wA).astype(np.float32), ((gB * nB) * wB).astype(np.float32)
        item.update(audio_pos=torch.from_numpy(pos), audio_int=torch.from_numpy(itf), mixture=torch.from_numpy(pos + itf),
                    eeg_swap=self._eeg(rowB, t))
        return item
