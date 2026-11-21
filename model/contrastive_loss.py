"""
Model + loss for the contrastive stage. Uses ONLY the explicit pairs produced by the dataset
(no in-batch negatives): each negative differs from its positive in exactly one factor.

  anchor EEG (subject s, trial r, t); logits, positive first:
      [ sim(eeg, a_pos),                 # positive
        sim(eeg, a_neg_time) x K,        # C1 negatives: same trial, audio shifted by K different delta (data.n_time_negs)
        sim(eeg_swap, a_pos) ]           # C2 negative: same subject/mixture/time, attended talker swapped
  other-subject EEG s' (C3), same audio a_pos:
      [ sim(eeg_subj2, a_pos),           # C3 positive: s' attended the same talker
        sim(eeg_subj2, a_neg_time),      # C1 negative applied to s'
        sim(eeg_subj2_neg, a_pos) ]      # C3 negative: s' attended the other talker
  Each set is a cross-entropy with the positive at index 0; missing negatives are masked out.

sim(e, a) = mean over frames of cosine(e_t, a_t), scaled by a learnable temperature.
Both towers run at 50 Hz, so frame i of EEG and audio cover the same 20 ms.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.contrastive_encoders import ContrastiveEncoders

NEG = -1e4   # logit for a missing negative (fp16-safe)
SHIFT_EDGES = [0.5 * i for i in range(11)] + [float("inf")]      # |time shift| bins (s) of the per-shift C1 accuracy (validation / test only)


def shift_key(lo, hi):
    return f"c1_shift/{lo:04.1f}-{'inf' if hi == float('inf') else f'{hi:04.1f}'}"


def frame_sim(e, a):
    """e, a: (B, F, d) -> (B,) mean frame-wise cosine similarity."""
    n = min(e.size(1), a.size(1))
    return (F.normalize(e[:, :n].float(), dim=-1) * F.normalize(a[:, :n].float(), dim=-1)).sum(-1).mean(1)


def frame_cos(e, a):
    """e, a: (B, F, d) -> (B, F) frame-wise cosine similarity."""
    n = min(e.size(1), a.size(1))
    return (F.normalize(e[:, :n].float(), dim=-1) * F.normalize(a[:, :n].float(), dim=-1)).sum(-1)


def aad_stats(out, mask, windows=(1, 2, 5, 10), fps=50):
    """AAD by cosine similarity: a decision is correct when cos(EEG, attended) > cos(EEG, interferer).
    out: cos_att / cos_int (B, F) frame-wise, and *_null for the mismatched-EEG control.
    A decision window of w seconds = mean cosine over ~w*fps frames; the clip is split into round(F/(w*fps)) equal chunks.
    Returns {name: (n_correct, n_decisions)}."""
    st = {}
    for tag in ("", "_null"):
        ca, ci = out["cos_att" + tag][mask], out["cos_int" + tag][mask]
        for w in windows:
            if ca.size(0) == 0:
                continue
            Fr = ca.size(1)                       # 498 frames for 10 s (EEG tower), not 500
            k = max(1, round(Fr / (w * fps)))     # whole non-overlapping chunks of ~w seconds
            n = Fr // k
            da = ca[:, :k * n].reshape(ca.size(0), k, n).mean(-1)
            di = ci[:, :k * n].reshape(ci.size(0), k, n).mean(-1)
            st[f"aad{tag}_{w}s"] = ((da > di).float().sum().detach(), da.numel())
    return st


def group_sim(e, a):
    """e: (B,M,F,d), a: (B,M',F',d) -> (B,M,M'): mean over frames of the cosine between every row item and every column item."""
    n = min(e.size(2), a.size(2))
    e = F.normalize(e[:, :, :n].float(), dim=-1)
    a = F.normalize(a[:, :, :n].float(), dim=-1)
    return torch.einsum("bitd,bjtd->bij", e, a) / n


def sym_infonce(S, pos_ok, neg_ok, scale):
    """Symmetric InfoNCE over a group. S: (B,M,M) similarities (row item i vs column item j), diagonal = positive pairs;
    pos_ok (B,M): member exists; neg_ok (B,M,M): off-diagonal pair is a valid negative. Every valid row (item i as anchor, the
    column items as candidates) and every valid column (item j as anchor, the row items as candidates) is a softmax cross-entropy
    with the diagonal as target. Per anchor: mean over its valid rows and columns; then mean over the anchors that have any.
    Returns (loss or None, anchors used (B,))."""
    M = S.size(1)
    eye = torch.eye(M, dtype=torch.bool, device=S.device)
    logits = scale * S
    masked = logits.masked_fill(~(neg_ok | eye), NEG)
    diag = logits.diagonal(dim1=1, dim2=2)
    row = torch.logsumexp(masked, 2) - diag                       # item i vs the column candidates
    col = torch.logsumexp(masked, 1) - diag                       # item j vs the row candidates
    has_r, has_c = pos_ok & neg_ok.any(2), pos_ok & neg_ok.any(1)
    n = has_r.sum(1) + has_c.sum(1)
    per = ((row * has_r).sum(1) + (col * has_c).sum(1)) / n.clamp(min=1)
    used = n > 0
    return (per[used].mean() if used.any() else None), used


def masked_ce(sims, valid, scale):
    """sims, valid: (N, K); column 0 is the positive (always valid)."""
    logits = torch.where(valid, scale * sims, torch.full_like(sims, NEG))
    return F.cross_entropy(logits, torch.zeros(sims.size(0), dtype=torch.long, device=sims.device))


class ContrastiveModule(nn.Module):
    def __init__(self, w_subj2=1.0, init_temp=0.07, w_c1=1.0, w_c2=1.0, w_c4=1.0, c4_margin=0.3, w_c3=0.0, c3_same_dt=2.0, **enc_kwargs):
        super().__init__()
        self.enc = ContrastiveEncoders(**enc_kwargs)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temp)))
        self.w_subj2 = w_subj2
        self.c4_margin = c4_margin
        self.c3_same_dt = float(c3_same_dt)                              # C3: same stimulus within this many seconds = the same audio (false-negative mask)
        self.tasks = self.TASKS + (("c3",) if w_c3 > 0 else ())          # tasks run by forward_task('all') / the trainer
        self.w_task = dict(c1=w_c1, c2=w_c2, c4=w_c4, c3=w_c3)                      # used by the per-pair-type (task) path only (C3 was removed; w_subj2 is for the legacy forward)

    def audio_layer_weights(self):
        return self.enc.audio_tower.layer_weights()

    @torch.no_grad()
    def aad_eval(self, b):
        """Frame-wise cosines of the EEG against the attended and the interfering clean source.
        *_null: the same audio scored against EEG of a different anchor (rolled by one) -> must be ~chance."""
        B = b["eeg"].size(0)
        e = self.enc.encode_eeg(b["eeg"], b["subject"])
        a = self.enc.encode_audio(torch.cat([b["audio_pos"], b["audio_int"]]))
        a_att, a_int = a[:B], a[B:]
        en = e.roll(1, 0)
        return dict(cos_att=frame_cos(e, a_att), cos_int=frame_cos(e, a_int),
                    cos_att_null=frame_cos(en, a_att), cos_int_null=frame_cos(en, a_int))

    # ------------------------------------------------------------------ per-pair-type path (pair_dataset batches)
    TASKS = ("c1", "c2", "c4")                                # the three base pair types; the loss divisor is always 3
    # C3 = AAD loss (optional, model.w_c3 > 0): EEG_i against [attended_j | interferer_j] of every anchor j in the batch, positive =
    # own attended audio, hardest negative = own interferer (same EEG / mixture / time). Columns that carry the anchor's own attended
    # source (other subject on the same trial, ...) are masked, as are duplicates of its own interferer. EEG -> audio direction only
    # (the interferer has no positive EEG). Not part of `infonce_loss`
    # (that stays C1+C2+C4 so checkpoint selection / old runs are comparable); logged as infonce_loss_c3 and acc_c3.
    TASK_SIMS = {"c1": ("C1 +  eeg,att", "C1 -  eeg,att shifted", "AAD   eeg,interferer"),     # per-anchor similarity columns each task fills
                 "c2": ("C2 -  eeg(B),att",),
                 "c4": ("C4 +  eeg,eeg(s')", "C4 -  eeg,eeg(s' on B)"),
                 "c3": ()}

    def forward_task(self, b, task, report_aad=True, return_sims=False):
        """ONE pair type on a pair_dataset batch: a symmetric InfoNCE over every anchor's own group (C1: time shifts, C2: other
        stimuli, C4: EEG vs EEG; see pair_dataset.py), one loss per anchor, averaged over the B anchors. Returns
        (loss, stats, sims); loss = w_task * L / 3, so the three task losses of a batch can be backpropagated one after the other and
        add up to their weighted mean (gradient accumulation). L is the mean over the anchors / rows that have the pair.
        task="all": the three together (validation); stats are merged, loss is their mean."""
        if task == "all":
            loss, stats, sims = 0.0, {}, {}
            for t in self.tasks:
                l, s, m = self.forward_task(b, t, report_aad, return_sims)
                loss = loss + l
                for k, (a, n) in s.items():
                    p = stats.get(k, (0.0, 0.0))
                    stats[k] = (p[0] + a, p[1] + n)
                sims.update(m)
            return (loss, stats, sims) if return_sims else (loss, stats)
        B, dev = b["subject"].size(0), b["subject"].device
        scale = self.logit_scale.exp().clamp(max=100)
        z = lambda x: x.float().sum().detach()
        nan = float("nan")
        zero = self.logit_scale.sum() * 0.0                       # graph-connected zero loss when no anchor has this group
        sims, stats = {}, {}

        def fill(vals, rows):                                     # (n,) values of the selected rows -> (B,), NaN elsewhere
            out = torch.full((B,), nan, device=dev)
            out[rows] = vals.detach().float()
            return out

        def mean_valid(x, valid):                                 # (n,K) mean over the valid entries of each row
            v = valid.float()
            return (x * v).sum(1) / v.sum(1).clamp(min=1)

        def best_valid(x, valid):                                 # (n,K) max over the valid entries (-2 if none)
            return x.masked_fill(~valid, -2.0).max(1).values

        def stimulus_task(g, eeg_key, rows):                      # C2: EEG members vs audio members of the same stimuli
            valid = g["valid"][rows]
            K1 = valid.size(1)
            e = self.enc.encode_eeg(g[eeg_key][rows].flatten(0, 1), g["subject"][rows].repeat_interleave(K1)).unflatten(0, (valid.size(0), K1))
            a = self.enc.encode_audio(g["audio"][rows].flatten(0, 1)).unflatten(0, (valid.size(0), K1))
            return group_sim(e, a), valid

        if task == "c1":                                          # each anchor: itself + 5 time shifts of the same trial
            g = b["c1"]
            G = g["eeg"].size(1)
            e = self.enc.encode_eeg(g["eeg"].flatten(0, 1), g["subject"].repeat_interleave(G)).unflatten(0, (B, G))
            a = self.enc.encode_audio(g["audio"].flatten(0, 1)).unflatten(0, (B, G))
            S = group_sim(e, a)                                   # (B,G,G): EEG_i vs audio_j of the anchor's own group
            L, _ = sym_infonce(S, torch.ones(B, G, dtype=torch.bool, device=dev), g["ok"], scale)    # B per-anchor losses -> their mean
            pos0 = S[:, 0, 0]
            stats["acc_c1"] = (z(pos0 > best_valid(S[:, 0, 1:], g["ok"][:, 0, 1:])), B)
            if not self.training and "delta" in g:                # REPORT ONLY (eval mode): C1 accuracy as a function of the shift
                d, okn = g["delta"][:, 1:], g["ok"][:, 0, 1:]
                beat = (pos0[:, None] > S[:, 0, 1:]).float()      # per negative: does the positive score higher than THIS shifted audio
                for lo, hi in zip(SHIFT_EDGES[:-1], SHIFT_EDGES[1:]):     # fixed key set on every batch / rank (empty bin: count 0)
                    m = okn & (d >= lo) & (d < hi)
                    stats[shift_key(lo, hi)] = ((beat * m).sum().detach(), m.sum().detach())
            hm, sim_int, aad_ok = b["has_mix"], torch.full((B,), nan, device=dev), pos0.new_zeros(0)
            if (report_aad or return_sims) and hm.any():          # REPORTING ONLY: no_grad pass on detached tensors
                with torch.no_grad():
                    sim_int[hm] = frame_sim(e[:, 0][hm].detach(), self.enc.encode_audio(b["audio_int"][hm]))
                    aad_ok = (1 - pos0[hm].detach()) < (1 - sim_int[hm])
            stats["aad_acc"] = (z(aad_ok), int(aad_ok.numel()))
            sims = {"C1 +  eeg,att": pos0.detach(), "C1 -  eeg,att shifted": mean_valid(S[:, 0, 1:], g["ok"][:, 0, 1:]).detach(),
                    "AAD   eeg,interferer": sim_int}
        elif task == "c2":
            g = b["c2"]
            rows = g["valid"][:, 1:].any(1) & g["valid"][:, 0]    # anchors with at least one negative stimulus
            n = int(rows.sum())
            if n == 0:
                L = zero
            else:
                S, valid = stimulus_task(g, "eeg", rows)          # (n,K1,K1): EEG(stimulus i) vs audio(stimulus j)
                neg_ok = valid[:, :, None] & valid[:, None, :] & ~torch.eye(valid.size(1), dtype=torch.bool, device=dev)
                L, _ = sym_infonce(S, valid, neg_ok, scale)
                col0 = S[:, 1:, 0]                                # EEG attending another stimulus vs the attended audio
                stats["acc_c2"] = (z(S[:, 0, 0] > best_valid(col0, valid[:, 1:])), n)
                sims = {"C2 -  eeg(B),att": fill(mean_valid(col0, valid[:, 1:]), rows)}
            stats.setdefault("acc_c2", (0.0, 0))
        elif task == "c3":                                        # AAD: EEG_i vs [attended_j | interferer_j] of the whole batch
            hm = b["has_mix"]
            n = int(hm.sum())
            if n == 0:
                L = zero
            else:
                g = b["c2"]                                       # member 0 of the c2 group = the anchor EEG and its (gain-scaled) attended audio
                idx = hm.nonzero().squeeze(1)                     # anchors with an interferer (rows of S)
                e = self.enc.encode_eeg(g["eeg"][idx][:, 0], g["subject"][idx])                          # (n,T',d)
                a_att = self.enc.encode_audio(g["audio"][:, 0])                                           # (B,T',d) every anchor's attended audio
                a_int = self.enc.encode_audio(b["audio_int"][idx])                                        # (n,T',d)
                S = torch.cat([group_sim(e[None], a_att[None])[0], group_sim(e[None], a_int[None])[0]], 1)  # (n, B+n)
                A_id, B_id, t0 = b["stim"], b["int_stim"], b["t_start"].float()
                close = lambda x, y, tx, ty: (x[:, None] == y[None, :]) & ((tx[:, None] - ty[None, :]).abs() < self.c3_same_dt)   # same source, overlapping window
                att_src = (A_id, t0)                              # column sources: att_j = (A_j, t_j) ; int_k = (B_k, t_k)
                int_src = (B_id[idx], t0[idx])
                ar = torch.arange(n, device=dev)
                valid = torch.ones(n, B + n, dtype=torch.bool, device=dev)
                own_att = torch.zeros(n, B, dtype=torch.bool, device=dev); own_att[ar, idx] = True
                own_int = torch.eye(n, dtype=torch.bool, device=dev)
                # false negatives: a column whose audio IS the anchor's attended source (other subject on the same trial, or the
                # interferer of a mixture whose attended talker is this anchor's) is not a negative
                fn_att = close(A_id[idx], att_src[0], t0[idx], att_src[1]) & ~own_att
                fn_int = close(A_id[idx], int_src[0], t0[idx], int_src[1]) & ~own_int
                # duplicates of the anchor's own interferer (same source) would count it several times in the denominator
                dup_att = close(B_id[idx], att_src[0], t0[idx], att_src[1]) & ~own_att
                dup_int = close(B_id[idx], int_src[0], t0[idx], int_src[1]) & ~own_int
                valid &= ~torch.cat([fn_att | dup_att, fn_int | dup_int], 1)
                logits = (scale * S).masked_fill(~valid, NEG)
                L = F.cross_entropy(logits, idx)                  # positive of anchor i = its own attended column idx[i]
                s_att, s_int = S[ar, idx], S[ar, B + ar]
                stats["acc_c3"] = (z(s_att > s_int), n)           # = the AAD decision at the training window length
            stats.setdefault("acc_c3", (0.0, 0))
        else:                                                     # c4: TRIPLET loss, 5 triplets (anchor, +ve_k, -ve_k) per anchor
            g = b["c4"]
            valid = g["valid"]                                    # (B,P): triplet k exists
            rows = valid.any(1)
            n = int(rows.sum())
            if n == 0:
                L = zero
            else:
                v = valid[rows]                                   # (n,P)
                sub_p = g["subject_p"][rows][v]                   # the -ve is the same subject as its +ve
                ea = self.enc.encode_eeg(g["eeg_a"][rows], g["subject_a"][rows])                       # (n,T',d) anchors
                ep = self.enc.encode_eeg(g["eeg_p"][rows][v], sub_p)                                   # (M,T',d) +ves: other subject, same trial
                en = self.enc.encode_eeg(g["eeg_n"][rows][v], sub_p)                                   # (M,T',d) -ves: same subject, other trial
                who = torch.arange(n, device=dev)[:, None].expand_as(v)[v]                             # anchor of each triplet
                s_ap, s_an = frame_sim(ea[who], ep), frame_sim(ea[who], en)                            # mean frame-wise cosine
                trip = F.relu(s_an - s_ap + self.c4_margin)                                            # relu(d(a,+) - d(a,-) + margin), d = 1 - cos
                cnt = torch.zeros(n, device=dev).index_add_(0, who, torch.ones_like(trip))
                L = (torch.zeros(n, device=dev).index_add_(0, who, trip) / cnt).mean()                 # mean over an anchor's triplets, then over anchors
                stats["acc_c4"] = (z(s_ap > s_an), int(trip.numel()))                                  # triplet satisfied (chance 0.5)
                per_anchor = lambda x: torch.zeros(n, device=dev).index_add_(0, who, x.detach().float()) / cnt
                sims = {"C4 +  eeg,eeg(s')": fill(per_anchor(s_ap), rows), "C4 -  eeg,eeg(s' on B)": fill(per_anchor(s_an), rows)}
            stats.setdefault("acc_c4", (0.0, 0))
        L = zero if L is None else L
        w = self.w_task[task] / len(self.TASKS)                   # divisor stays 3 so enabling C3 does not rescale C1/C2/C4
        if task != "c3":                                          # infonce_loss = C1+C2+C4 only (C3/AAD has its own key)
            stats["infonce_loss"] = ((L * self.w_task[task]).detach() * B, B)    # summed over the 3 tasks: count 3B -> mean = weighted mean of L
        stats[f"infonce_loss_{task}"] = (L.detach() * B, B)
        if return_sims:                                           # fixed key set every batch (all-NaN column when the pair is absent)
            sims = {k: sims[k] if k in sims else torch.full((B,), nan, device=dev) for k in self.TASK_SIMS[task]}
        return w * L, stats, (sims if return_sims else {})

    def forward(self, b, report_aad=True, return_sims=False, task=None):
        if task is not None:
            return self.forward_task(b, task, report_aad, return_sims)
        B, dev = b["eeg"].size(0), b["eeg"].device
        h2, hs, h2n = b["has_subj2"], b["has_swap"], b["has_subj2_neg"]
        keys = [("eeg_subj2", h2), ("eeg_swap", hs), ("eeg_subj2_neg", h2n)]
        sid = [b["subject"], b["subject2"][h2], b["subject"][hs], b["subject2_neg"][h2n]]   # whose EEG each window is
        e = self.enc.encode_eeg(torch.cat([b["eeg"]] + [b[k][h] for k, h in keys]), torch.cat(sid))     # one EEG pass
        e0, i = e[:B], B
        full = {}
        for (k, h) in keys:                      # scatter back to per-anchor slots
            n = int(h.sum()); full[k] = (e[i:i + n], h); i += n
        hm = b["has_mix"]
        extra = b.get("audio_neg_extra")                     # (B, K-1, N) when data.n_time_negs > 1
        K1 = 0 if extra is None else extra.size(1)
        parts = [b["audio_pos"], b["audio_neg_time"]] + ([extra.reshape(B * K1, -1)] if K1 else [])
        a = self.enc.encode_audio(torch.cat(parts))                                        # one audio pass (training pairs only)
        a_pos, a_neg = a[:B], a[B:2 * B]
        negs = [a_neg] + ([a[2 * B:][k::K1] for k in range(K1)] if K1 else [])               # K time-shifted audios per anchor
        scale = self.logit_scale.exp().clamp(max=100)

        def sim_slot(k, ref):                    # (B,) sims, zeros where the slot is empty
            out = torch.zeros(B, device=dev)
            emb, h = full[k]
            if emb.size(0):
                out[h] = frame_sim(emb, ref[h])
            return out

        on = torch.ones(B, dtype=torch.bool, device=dev)
        pos0 = frame_sim(e0, a_pos)
        neg0s = [frame_sim(e0, n) for n in negs]
        neg0 = neg0s[0]
        tm = b.get("time_neg_mask")                          # (B, K) bool when data.n_time_negs_range is set: which C1 negatives are real
        tmask = [on] * len(negs) if tm is None else [tm[:, k] for k in range(len(negs))]
        sw = sim_slot("eeg_swap", a_pos)
        loss0 = masked_ce(torch.stack([pos0] + neg0s + [sw], 1),
                          torch.stack([on] + tmask + [hs], 1), scale)

        pos2, neg2s = sim_slot("eeg_subj2", a_pos), sim_slot("eeg_subj2_neg", a_pos)
        neg2ts = []
        for n in negs:                                       # C1 negatives applied to the other subject
            v = torch.zeros(B, device=dev)
            if h2.any():
                v[h2] = frame_sim(full["eeg_subj2"][0], n[h2])
            neg2ts.append(v)
        neg2t = neg2ts[0]
        loss2 = e0.sum() * 0.0
        if h2.any():
            loss2 = masked_ce(torch.stack([pos2] + neg2ts + [neg2s], 1)[h2],
                              torch.stack([on] + tmask + [h2n], 1)[h2], scale)
        loss = loss0 + self.w_subj2 * loss2

        # (sum, count) pairs so ranks/batches aggregate exactly. The key set is fixed (count 0 = absent).
        z = lambda x: x.float().sum().detach()
        cnt = lambda m: int(m.sum())
        m3 = h2 & h2n
        # AAD is REPORTING ONLY: separate no_grad pass on detached tensors, never part of the loss.
        # Triplet (eeg, attended, interferer) is correct (label 1) iff cos_dist(eeg, att) < cos_dist(eeg, int),
        # with cos_dist = 1 - frame-mean cosine similarity.
        aad_ok = pos0.new_zeros(0)
        sim_int = torch.full((B,), float("nan"), device=dev)
        if (report_aad or return_sims) and hm.any():
            with torch.no_grad():
                a_int = self.enc.encode_audio(b["audio_int"][hm])
                sim_int[hm] = frame_sim(e0[hm].detach(), a_int)
                aad_ok = (1 - pos0[hm].detach()) < (1 - sim_int[hm])
        stats = {"infonce_loss": (loss.detach() * B, B),
                 "aad_acc": (z(aad_ok), int(aad_ok.numel())),
                 "acc_c1": (z(pos0 > torch.where(torch.stack(tmask, 1), torch.stack(neg0s, 1), torch.full_like(torch.stack(neg0s, 1), -2.0)).max(1).values), B),           # C1: beats every time-shifted audio
                 "acc_c2": (z((pos0 > sw)[hs]), cnt(hs)),                                # C2: beats the swapped-attention EEG
                 "acc_c3": (z((pos2 > neg2s)[m3]), cnt(m3))}                             # C3: other-subject pos beats other-talker neg
        if not return_sims:
            return loss, stats
        nan = float("nan")
        mask = lambda x, m: torch.where(m, x.detach(), torch.full_like(x, nan))
        sims = {                                   # (B,) cosine similarities, NaN where the pair does not exist
            "C1 +  eeg,att":          pos0.detach(),                    # also the attended side of AAD
            "C1 -  eeg,att shifted":  neg0.detach(),
            "C2 -  eeg(B),att":       mask(sw, hs),
            "C3 +  eeg(s'),att":      mask(pos2, h2),
            "C3 -t eeg(s'),att shift": mask(neg2t, h2),
            "C3 -  eeg(s' on B),att": mask(neg2s, h2n),
            "AAD   eeg,interferer":   sim_int}
        return loss, stats, sims
