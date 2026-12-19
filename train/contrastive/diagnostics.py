"""
Validation diagnostics (plots and extra metrics) mixed into the Trainer.

Every method works on one evaluation set `es` (see trainer.EvalSet) and uses the Trainer's
model / device / wandb / config. Outputs go to <out_dir>/<folder>[/<dataset>]/epoch_NNN.* and to wandb.
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from cos_map import render_clusters, render_subject_map, render_subject_report, render_cos_matrix, render_cos_dists, N_SHIFTS
from embed_plot import render_eeg_embeddings
from model.trace.contrastive_loss import frame_sim, SHIFT_EDGES, shift_key


class Diagnostics:
    """Mixin: plots and recording-level metrics computed after every validation epoch."""

    # ------------------------------------------------------------ helpers
    def _out_dir(self, folder, es=None):
        """Create and return <out_dir>/<folder>[/<dataset>].
        ARGS
           folder : sub-folder name, str
           es     : evaluation set whose dataset name extends the path, EvalSet or None
        Returns
           Path of the created folder, str
        """
        d = os.path.join(self.cfg.train.out_dir, folder, *([es.name] if es is not None and es.name else []))
        os.makedirs(d, exist_ok=True)
        return d

    def _save_fig(self, fig, stem, key, prefix, epoch, dpi=110, tight=True):
        """Save a figure as <stem>.png, close it and log it to wandb.
        ARGS
           fig    : matplotlib figure
           stem   : output path without extension, str
           key    : wandb image name, str
           prefix : wandb namespace (val / val/<dataset>), str
           epoch  : 0-based epoch index, int
           dpi    : image resolution, int
           tight  : crop the figure to its content, bool
        """
        fig.savefig(stem + ".png", dpi=dpi, bbox_inches="tight" if tight else None)
        plt.close(fig)
        self.log_image(prefix, key, stem + ".png", epoch + 1)

    def _encode_eeg_chunks(self, eeg, ids, chunk):
        """Encode EEG windows in chunks and time-pool each embedding.
        ARGS
           eeg   : EEG windows, tensor (N, T, 64)
           ids   : subject id per window, tensor (N,)
           chunk : windows per forward pass, int
        Returns
           Time-averaged embeddings, float tensor (N, d) on CPU
        """
        out = []
        with self._eval_mode(), self._autocast():
            for k in range(0, len(ids), chunk):
                e = self.model.enc.encode_eeg(eeg[k:k + chunk].to(self.device).float(), ids[k:k + chunk])
                out.append(e.float().mean(1).cpu())
        return torch.cat(out)

    # ------------------------------------------------------------ recording-level swap accuracy
    @torch.no_grad()
    def _swap_acc(self, es):
        """KUL swap accuracy over whole held-out recordings (rank 0), independent of the attn_swap loss.
        ARGS
           es : evaluation set (val or test), EvalSet
        Returns
           Share of windows with cos(e1, a1) > cos(e1, a2) over every swap pair held out together, float; None without such pairs
        """
        ds, m = es.ds, es.ds.m
        if "partner" not in m.columns or "dataset" not in m.columns:
            return None
        pairs = []
        for r in np.flatnonzero((m.dataset == "kul").to_numpy() & ds._in_split):
            r2 = ds.row_of.get((m.subject[r], m.partner[r])) if m.partner[r] != "" else None
            if r2 is not None and m.split[r2] != "train":              # partner trial must be held out too
                pairs.append((int(r), r2))
        if not pairs:
            return None
        dev, hit, n = self.device, 0, 0
        enc = self.model.enc
        with self._eval_mode():
            for r1, r2 in pairs:
                s, A, B = m.subject[r1], m.stim[r1], m.stim[r2]
                starts = [i * ds.seg_s for i in range(int(min(m.usable_s[r1], m.usable_s[r2]) // ds.seg_s))]
                sid = ds.sub_id[s]
                for i in range(0, len(starts), self.swap_batch):
                    ts = starts[i:i + self.swap_batch]
                    eeg1 = torch.stack([ds._eeg(r1, t) for t in ts]).to(dev)
                    au1, au2 = [], []
                    for t in ts:
                        w1, g1, _ = ds._attended_audio(r1, t, A, B)
                        w2, g2, _ = ds._attended_audio(r2, t, B, A)
                        au1.append(torch.from_numpy((g1 * w1).astype(np.float32)))
                        au2.append(torch.from_numpy((g2 * w2).astype(np.float32)))
                    with self._autocast():
                        e1 = enc.encode_eeg(eeg1, torch.full((len(ts),), sid, device=dev))
                        a1 = enc.encode_audio(torch.stack(au1).to(dev))
                        a2 = enc.encode_audio(torch.stack(au2).to(dev))
                    hit += int((frame_sim(e1, a1) > frame_sim(e1, a2)).sum())
                    n += len(ts)
        return hit / n if n else None

    # ------------------------------------------------------------ driver
    def run_diagnostics(self, es, epoch, shift, sims, keys):
        """Create, save and log every enabled plot of one validation set.
        ARGS
           es    : validation set, EvalSet
           epoch : 0-based epoch index, int
           shift : per-shift time_shift accuracy {key: float}
           sims  : per-batch cosine similarities of every pair type, list of {name: ndarray}
           keys  : per-batch (trial row, window start) of every anchor, list of ndarray (B, 2)
        """
        if self.cfg.train.cos_sim_map:                                   # collective: every rank takes part
            self._cos_sim_map(es, epoch, sims, keys, self._pair_matrix(es) if es.pair_set is not None else None)
        if not self.main:
            return
        self._shift_plot(es, shift, epoch)
        if es.subj_set is not None:
            self._subject_map(es, epoch)
        if es.cluster_set is not None:
            self._cluster_plot(es, epoch)
        if es.probe is not None:
            self._plot_eeg_embeddings(es, epoch)

    # ------------------------------------------------------------ time_shift accuracy vs time shift
    def _shift_plot(self, es, shift, epoch):
        """Plot time_shift accuracy against |time shift|, one line per validation epoch so far (older ones faded).
        ARGS
           es    : validation set, EvalSet
           shift : per-shift time_shift accuracy {time_shift_bin/<lo>-<hi>: float}
           epoch : 0-based epoch index, int
        """
        pts = [(lo + (0.25 if hi == float("inf") else (hi - lo) / 2), shift[shift_key(lo, hi)])
               for lo, hi in zip(SHIFT_EDGES[:-1], SHIFT_EDGES[1:]) if shift_key(lo, hi) in shift]     # (bin centre, accuracy)
        if not pts:
            return
        hist = self._shift_hist.setdefault(es.name, {})
        hist[epoch + 1] = pts
        fig, ax = plt.subplots(figsize=(6, 4))
        last = max(hist)
        for e, p in sorted(hist.items()):
            x, y = zip(*p)
            ax.plot(x, y, "-o", ms=3, lw=2 if e == last else 1, alpha=1.0 if e == last else 0.15 + 0.5 * e / last,
                    color="C3" if e == last else "C0", label=f"epoch {e}" if e == last else None)
        ax.set_xlabel("|time shift| of the negative audio (s), bin centre")
        ax.set_ylabel("share of negatives the positive beats")
        ax.set_title(f"time_shift accuracy vs |time shift| ({es.name or 'val'}), epoch {epoch + 1}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        stem = os.path.join(self._out_dir("time_shift", es), f"epoch_{epoch + 1:03d}")
        self._save_fig(fig, stem, "time_shift_plot", self.prefix(es), epoch, dpi=110, tight=False)

    # ------------------------------------------------------------ subject information map
    def _build_subject_set(self, n, w, ds):
        """Pick fixed validation windows for the subject map (loaded once, float16).
        ARGS
           n  : max number of subjects, int
           w  : about this many windows per subject, int
           ds : validation dataset, PairDataset
        Returns
           Dict with eeg (N, T, 64), owner (N,), half (N,) in {0, 1}, subjects (list), ids (n_subjects,)
        """
        rng = np.random.default_rng(self.seeds["subject"])
        slots = {}
        for i, (row, t) in enumerate(ds.anchors):
            slots.setdefault(row, []).append((t, i))
        picks = {}
        for sname in ds.subjects:
            per = []
            for r in (r for r in ds.by_sub[sname] if r in slots):         # non-overlapping windows of each recording
                sel, last = [], -1e9
                for t, i in sorted(slots[r]):
                    if t - last >= ds.seg_s - 1e-6:
                        sel.append(i)
                        last = t
                per.append(sel)
            order = sorted(range(len(per)), key=lambda j: len(per[j]))
            quota, left, remaining = {}, len(per), w
            for j in order:                                               # water-filling: short recordings give all, the rest share
                quota[j] = min(len(per[j]), remaining // left)
                remaining -= quota[j]
                left -= 1
            chosen = []
            for j, sel in enumerate(per):
                q = quota.get(j, 0)
                if q:
                    idx = np.unique(np.round(np.linspace(0, len(sel) - 1, q)).astype(int))
                    h = len(idx) // 2                                     # earlier half of a recording = half 0, later = half 1
                    chosen += [(sel[k], int(m >= h)) for m, k in enumerate(idx)]
            if sum(h == 0 for _, h in chosen) >= 2 and sum(h == 1 for _, h in chosen) >= 2:
                picks[sname] = chosen
        subs = sorted(rng.permutation(sorted(picks))[:n].tolist())
        eeg, owner, half = [], [], []
        for k, sname in enumerate(subs):
            for i, h in picks[sname]:
                eeg.append(ds._eeg(ds.anchors[i][0], ds.anchors[i][1]).half())
                owner.append(k)
                half.append(h)
        return dict(eeg=torch.stack(eeg), owner=np.array(owner), half=np.array(half), subjects=subs,
                    ids=torch.tensor([ds.sub_id[x] for x in subs]))

    @torch.no_grad()
    def _subject_map(self, es, epoch):
        """Measure how much subject identity the EEG embedding carries (split-half cosine map + subject classification).
        ARGS
           es    : validation set with a subject set, EvalSet
           epoch : 0-based epoch index, int
        """
        S_ = es.subj_set
        own, half = S_["owner"], S_["half"]
        Z = self._encode_eeg_chunks(S_["eeg"], S_["ids"][own], 64)
        Z = F.normalize(Z, dim=-1).numpy()
        N = len(S_["subjects"])
        unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
        A = unit(np.stack([Z[(own == k) & (half == 0)].mean(0) for k in range(N)]))      # one embedding per subject and half
        B = unit(np.stack([Z[(own == k) & (half == 1)].mean(0) for k in range(N)]))
        S = A @ B.T                                                                      # rows half 0, columns half 1
        eye = np.eye(N, dtype=bool)
        diag, offd = float(S[eye].mean()), float(S[~eye].mean())
        pred = S.argmax(1)
        acc = float((pred == np.arange(N)).mean())
        top5 = float((np.argsort(-S, 1)[:, :min(5, N)] == np.arange(N)[:, None]).any(1).mean())
        rng = np.random.default_rng(0)
        shuf = np.array([(pred == rng.permutation(N)).mean() for _ in range(200)])      # accuracy with shuffled subject labels
        kmax = min(int(((own == k) & (half == 1)).sum()) for k in range(N))
        ks = sorted({k for k in (1, 2, 5, 10, 25, kmax) if k <= kmax})
        acc_k = []
        for k in ks:                                                                     # query = mean of k random half-1 windows
            ok = []
            for _ in range(20):
                for s in range(N):
                    w = Z[(own == s) & (half == 1)]
                    q = unit(w[rng.choice(len(w), k, replace=False)].mean(0))
                    ok.append(int((A @ q).argmax() == s))
            acc_k.append(float(np.mean(ok)))
        chance = 1.0 / N
        win = int(np.mean([(own == k).sum() for k in range(N)]))
        stem = os.path.join(self._out_dir("subject_maps", es), f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", S=S, subjects=np.array(S_["subjects"]), diag=diag, offdiag=offd, acc=acc, top5=top5,
                            chance=chance, shuffled_mean=shuf.mean(), shuffled_std=shuf.std(), ks=np.array(ks), acc_k=np.array(acc_k))
        note = (f"{N} subjects x ~{win} windows | diag {diag:.3f}  offdiag {offd:.3f}  gap {diag - offd:.3f} | "
                f"subject accuracy {acc:.3f} (top-5 {top5:.3f}) vs chance {chance:.3f}, shuffled labels {shuf.mean():.3f}+-{shuf.std():.3f}")
        fig = render_subject_report(S, ks, acc_k, chance, shuf.mean(), shuf.std(),
                                    f"subject information in the EEG embedding (held-out trials), epoch {epoch} (step {self.step})", note,
                                    seg_s=self.cfg.data.seg_s)
        self._save_fig(fig, stem, "subject_map", self.prefix(es), epoch)

    @torch.no_grad()
    def _subject_matrix_map(self, epoch):
        """Plot the cosine similarity between the learnt per-subject matrices (or embeddings) of the EEG tower.
        ARGS
           epoch : 0-based epoch index, int
        """
        t = self.model.enc.eeg_tower
        w = t.subj_w if getattr(t, "subj_w", None) is not None else getattr(t, "subj_emb", None)
        if w is None:
            return
        W = F.normalize(w.detach().float().reshape(w.size(0), -1), dim=-1).cpu().numpy()
        S = W @ W.T
        inv = {i: s.replace("sub-", "") for s, i in self.train_ds.sub_id.items()}
        names = [inv[i] for i in range(len(S))]
        off = S[~np.eye(len(S), dtype=bool)]
        stem = os.path.join(self._out_dir("subject_matrix_maps"), f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", S=S, subjects=np.array(names))
        fig = render_subject_map(S, names, f"cosine similarity of the per-subject matrices W_s, epoch {epoch} (step {self.step})",
                                 f"off-diagonal mean {off.mean():.3f}, std {off.std():.3f}", axis="subject", cbar="cosine(W_s, W_s')",
                                 clip_diag=True, ticks=False)
        self._save_fig(fig, stem, "subject_matrix_map", "val", epoch)

    # ------------------------------------------------------------ embedding clusters
    @staticmethod
    def _short_trial(t):
        """Shorten a trial name to s<session>r<run>.
        ARGS
           t : trial name, str
        Returns
           Short label, str
        """
        m = re.search(r"ses-\D*(\d+)\W+run-(\d+)", str(t))
        return f"s{m.group(1)}r{m.group(2)}" if m else str(t)[-8:]

    def _build_cluster_set(self, n, ds):
        """Pick about n validation windows spread evenly over subjects and trials (loaded once).
        ARGS
           n  : number of windows, int
           ds : validation dataset, PairDataset
        Returns
           Dict with eeg (N, T, 64), sid (N,), labels {subject / trial / stimulus (+time): list of N str}
        """
        rng = np.random.default_rng(self.seeds["cluster"])
        slots = {}
        for i, (row, _) in enumerate(ds.anchors):
            slots.setdefault(row, []).append(i)
        by_sub = {}
        for r in slots:
            by_sub.setdefault(ds.m.subject[r], []).append(r)
        for s in by_sub:
            rng.shuffle(by_sub[s])
        if len(slots) > n:                                          # one window per recording, round-robin over subjects
            rows = [by_sub[s][k] for k in range(max(map(len, by_sub.values()))) for s in sorted(by_sub) if len(by_sub[s]) > k][:n]
            k_per = 1
        else:
            rows, k_per = [r for s in sorted(by_sub) for r in by_sub[s]], int(np.ceil(n / len(slots)))
        idx = [int(i) for r in rows for i in rng.permutation(slots[r])[:k_per]]
        idx = [idx[j] for j in np.sort(rng.permutation(len(idx))[:n])]
        eeg, sid, subj, trial, stim, stim_ids = [], [], [], [], [], {}
        for i in idx:
            row, slot = ds.anchors[i]
            eeg.append(ds._eeg(row, slot))
            sid.append(ds.sub_id[ds.m.subject[row]])
            subj.append(str(ds.m.subject[row]).replace("sub-", ""))
            trial.append(self._short_trial(ds.m.trial[row]))
            key = (ds.m.stim[row], float(slot))                     # same stimulus at the same time stamp = same label
            stim.append(f"A{stim_ids.setdefault(key, len(stim_ids))}")
        return dict(eeg=torch.stack(eeg), sid=torch.tensor(sid), labels={"subject": subj, "trial": trial, "stimulus (+time)": stim})

    @torch.no_grad()
    def _cluster_plot(self, es, epoch):
        """Draw a 2-D t-SNE (PCA fallback) of the pooled EEG embeddings of the fixed cluster windows, coloured by subject / trial / stimulus.
        ARGS
           es    : validation set with a cluster set, EvalSet
           epoch : 0-based epoch index, int
        """
        C = es.cluster_set
        Z = F.normalize(self._encode_eeg_chunks(C["eeg"], C["sid"], 32), dim=-1).numpy()
        try:
            from sklearn.manifold import TSNE
            xy = TSNE(2, perplexity=min(30, max(5, len(Z) // 4)), init="pca", random_state=0).fit_transform(Z)
            how = "t-SNE"
        except Exception:
            from sklearn.decomposition import PCA
            xy, how = PCA(2).fit_transform(Z), "PCA"
        stem = os.path.join(self._out_dir("clusters", es), f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", xy=xy, emb=Z.astype(np.float16), **{k.split()[0]: np.array(v) for k, v in C["labels"].items()})
        fig = render_clusters(xy, C["labels"], f"{how} of {len(Z)} pooled EEG embeddings (held-out trials), epoch {epoch} (step {self.step})")
        self._save_fig(fig, stem, "clusters", self.prefix(es), epoch, dpi=130)

    # ------------------------------------------------------------ pair similarity matrix / distributions
    def _build_pair_set(self, n, ds):
        """Pick n fixed validation anchors with up to 5 positive and 3 negative pair types each (loaded once).
        +ve (5): own EEG and up to 4 other subjects' EEG on the same audio and time. -ve (mean of up to N_SHIFTS each):
        own EEG with time-shifted audio (time_shift), own EEG on an interferer (attn_swap), other subjects' EEG on an interferer.
        ARGS
           n  : number of anchors, int
           ds : validation dataset, PairDataset
        Returns
           List of n dicts (subject, sid, audio, eeg_pos, eeg_swap, eeg_subj_swap); missing partners stay empty
        """
        rng, out = np.random.default_rng(self.seeds["pair"]), []
        ok = lambda x, stim, t: (x, stim) in ds.row_of and ds.m.usable_s[ds.row_of[(x, stim)]] >= t + ds.seg_s
        recs, seen = [], set()                                       # anchors with as many other-subject positives as the split offers
        for i, (row, slot) in enumerate(ds.anchors):
            s, A, t = ds.m.subject[row], ds.m.stim[row], float(slot)
            if (A, slot) in seen:
                continue
            seen.add((A, slot))
            recs.append((i, sum(1 for x in ds.users[A] if x != s and ok(x, A, t)), bool(ds.interferer_candidates(row, t))))
        with_int = [r for r in recs if r[2]]                          # prefer anchors with an interferer; fall back to any if the split has none
        recs = [(i, n_) for i, n_, _ in (with_int or recs)]
        if not recs:
            return []
        want = min(4, max(n_ for _, n_ in recs))
        by_sub = {}                                                  # one anchor per subject first, repeats only if fewer than n subjects
        for i in rng.permutation([i for i, n_ in recs if n_ >= want]):
            by_sub.setdefault(ds.m.subject[ds.anchors[i][0]], []).append(int(i))
        subs = sorted(by_sub)
        order = [by_sub[x][k] for k in range(max(map(len, by_sub.values()))) for x in subs if len(by_sub[x]) > k]
        for i in order:
            row, slot = ds.anchors[i]
            s, A, t = ds.m.subject[row], ds.m.stim[row], float(slot)
            others = [x for x in ds.users[A] if x != s and ok(x, A, t)]
            cands = ds.interferer_candidates(row, t)
            pos_x = [others[j] for j in rng.permutation(len(others))[:4]]
            cands = [b for b in cands if b in ds.users] or sorted(        # partner trial not in this split (its EEG lives elsewhere): use any other trial of the split
                b for b, rs in ds.by_stim.items() if b != A and any(ds.m.dataset[r] == ds.m.dataset[row] for r in rs))
            cands_own = [b for b in cands if (s, b) in ds.row_of]          # own EEG exists only on stimuli the subject heard (not on synthetic interferers)
            Bs = [cands_own[j] for j in rng.permutation(len(cands_own))[:N_SHIFTS]]
            sw = [(x, b) for b in cands for x in ds.users.get(b, ()) if x != s and ok(x, b, t)]
            sw = [sw[j] for j in rng.permutation(len(sw))[:N_SHIFTS]]
            deltas = [ds._delta(rng, t, ds.m.usable_s[row]) for _ in range(N_SHIFTS)]
            eeg = lambda who, stim: ds._eeg(ds.row_of[(who, stim)], t)
            out.append(dict(
                subject=s,
                sid=dict(pos=[ds.sub_id[s]] + [ds.sub_id[x] for x in pos_x], swap=[ds.sub_id[s]] * len(Bs), subj_swap=[ds.sub_id[x] for x, _ in sw]),
                audio=[torch.from_numpy(ds._wav(row, t + d)) for d in [0.0] + deltas],     # attended audio at 0 and at the shifts
                eeg_pos=[eeg(s, A)] + [eeg(x, A) for x in pos_x],
                eeg_swap=[eeg(s, b) for b in Bs],
                eeg_subj_swap=[eeg(x, b) for x, b in sw]))
            if len(out) == n:
                break
        return out

    @torch.no_grad()
    def _pair_matrix(self, es):
        """Compute the cosine similarity of every pair of the fixed pair set.
        ARGS
           es : validation set with a pair set, EvalSet
        Returns
           Similarities, float ndarray (n_anchors, 8): 5 positives, then shifted / swapped / other-subject negatives; NaN where absent
        """
        M = np.full((len(es.pair_set), 8), np.nan, dtype=np.float32)
        enc, dev = self.model.enc, self.device
        with self._eval_mode():
            for r, p in enumerate(es.pair_set):
                with self._autocast():
                    a = enc.encode_audio(torch.stack(p["audio"]).to(dev))                                    # (1+K, F, d)
                    xs = p["eeg_pos"] + p["eeg_swap"] + p["eeg_subj_swap"]
                    ids = p["sid"]["pos"] + p["sid"]["swap"] + p["sid"]["subj_swap"]
                    e = enc.encode_eeg(torch.stack(xs).to(dev), torch.tensor(ids))                           # every EEG window of the anchor
                k, ns = len(p["eeg_pos"]), len(p["eeg_swap"])
                sim = lambda ei, ai: float(frame_sim(e[ei:ei + 1], a[ai:ai + 1]))
                for c in range(k):
                    M[r, c] = sim(c, 0)                                                                      # +ve: own / other subjects
                M[r, 5] = np.mean([sim(0, j) for j in range(1, a.size(0))])                                  # -ve: shifted audio
                if ns:
                    M[r, 6] = np.mean([sim(k + j, 0) for j in range(ns)])                                    # -ve: own EEG on interferers
                if p["eeg_subj_swap"]:
                    M[r, 7] = np.mean([sim(k + ns + j, 0) for j in range(len(p["eeg_subj_swap"]))])          # -ve: other subjects on interferers
        return M

    def _cos_sim_map(self, es, epoch, sims, keys, pair_matrix=None):
        """Gather per-anchor similarities from all ranks, drop sampler-padding duplicates, save and log the similarity plots.
        ARGS
           es          : validation set, EvalSet
           epoch       : 0-based epoch index, int
           sims        : per-batch similarities of every pair type, list of {name: ndarray (B,)}
           keys        : per-batch (trial row, window start), list of ndarray (B, 2)
           pair_matrix : output of _pair_matrix, ndarray (n_anchors, 8) or None
        """
        local = ({k: np.concatenate([s[k] for s in sims]) for k in sims[0]}, np.concatenate(keys)) if sims else ({}, None)
        parts = [local]
        if self.ddp:
            parts = [None] * self.world
            dist.all_gather_object(parts, local)
        if not self.main:
            return
        parts = [p for p in parts if p[1] is not None]
        K = np.concatenate([p[1] for p in parts])
        S = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        _, first = np.unique(K, axis=0, return_index=True)                  # one row per (trial, start time)
        order = first[np.lexsort((K[first, 1], K[first, 0]))]               # natural order: trial, then time
        S = {k: v[order] for k, v in S.items()}
        stem = os.path.join(self._out_dir("cos_sim_maps", es), f"epoch_{epoch:03d}")
        extra = dict(pair_matrix=pair_matrix, pair_subjects=np.array([str(p["subject"]) for p in es.pair_set])) if pair_matrix is not None else {}
        np.savez_compressed(stem + ".npz", row=K[order, 0], t_start=K[order, 1], **{k.strip(): v for k, v in S.items()}, **extra)
        ttl = f"epoch {epoch} (step {self.step})"
        figs = {"dist": render_cos_dists(S, f"validation cosine similarity distributions, {ttl}")}
        if pair_matrix is not None:
            figs["matrix"] = render_cos_matrix(pair_matrix, [p["subject"] for p in es.pair_set], f"cosine similarity per subject, {ttl}")
        for name, fig in figs.items():
            self._save_fig(fig, f"{stem}_{name}", f"cos_sim_{name}", self.prefix(es), epoch)

    # ------------------------------------------------------------ embeddings of fixed probe signals
    def _select_probe_items(self, ds):
        """Pick fixed validation anchors (different subject and stimulus, with a mixture) so the same signals are plotted every epoch.
        ARGS
           ds : validation dataset, PairDataset
        Returns
           List of dicts {item: dataset sample, label: str}, at most probe_n long
        """
        n, N, picked, seen = self.probe_n, len(ds), [], set()
        for k in range(4 * n):                                              # spread over the set, skip repeats of subject / stimulus
            i = int((k + 0.5) * N / (4 * n))
            row = ds.anchors[i][0]
            key_s, key_a = ds.m.subject[row], ds.m.stim[row]
            if key_s in seen or key_a in {x[1] for x in picked}:
                continue
            it = ds[i]
            if it["has_mix"]:
                picked.append((key_s, key_a, i, it))
                seen.add(key_s)
            if len(picked) == n:
                break
        return [dict(item=it, label=f"{sub} | {stim} | t={float(it['t_start']):.0f}s") for sub, stim, _, it in picked]

    @torch.no_grad()
    def _plot_eeg_embeddings(self, es, epoch):
        """Plot the EEG embeddings of the probe signals and their frame-wise cosine to the attended / interfering audio.
        ARGS
           es    : validation set with probe items, EvalSet
           epoch : 0-based epoch index, int
        """
        enc, dev, out = self.model.enc, self.device, []
        cn = lambda x, y: (F.normalize(x.float(), dim=-1) * F.normalize(y.float(), dim=-1)).sum(-1)
        with self._eval_mode():
            for pr in es.probe:
                it = pr["item"]
                with self._autocast():
                    e = enc.encode_eeg(it["stim_eeg_s"][:1].to(dev), torch.tensor([int(it["subject"])]))
                    a = enc.encode_audio(torch.stack([it["stim_audio"][0], it["audio_int"]]).to(dev))
                n = min(e.size(1), a.size(1))
                out.append(dict(eeg_emb=e[0, :n].float().cpu().numpy(), audio_emb=a[0, :n].float().cpu().numpy(),
                                cos_att=cn(e[0, :n], a[0, :n]).cpu().numpy(), cos_int=cn(e[0, :n], a[1, :n]).cpu().numpy(), label=pr["label"]))
        stem = os.path.join(self._out_dir("eeg_embeddings", es), f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", **{f"eeg_emb_{j}": o["eeg_emb"].astype(np.float16) for j, o in enumerate(out)},
                            labels=np.array([o["label"] for o in out]))
        fig = render_eeg_embeddings(out, title=f"EEG embeddings of {len(out)} fixed validation signals, epoch {epoch} (step {self.step})")
        self._save_fig(fig, stem, "eeg_embeddings", self.prefix(es), epoch, dpi=100)
