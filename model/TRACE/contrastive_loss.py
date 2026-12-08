"""
Model and losses of the contrastive stage, on the explicit groups built by pair_dataset.py (each negative differs from its positive in one factor).

  time_shift  EEG(t) vs audio at t (positive) and at K shifted times (negatives), symmetric InfoNCE over the anchor's group
  attn_swap   EEG vs audio of other stimuli (or, KUL: the other talker of the same mixture), symmetric InfoNCE / masked CE
  sub_inv     triplet hinge on EEG vs EEG: other subject on the same trial (+ve) vs same subject on another trial (-ve)
  C3  AAD (optional)  InfoNCE of each EEG over the batch's [attended | interferer] audio; not part of infonce_loss

sim(e, a) = mean over frames of cos(e_t, a_t), scaled by a learnable temperature. Both towers run at 50 Hz (frame i = the same 20 ms).
The legacy joint forward (task=None) is kept only for old checkpoints / eval_aad.py.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.TRACE.contrastive_encoders import ContrastiveEncoders

NEG = -1e4   # logit for a missing negative (fp16-safe)
SHIFT_EDGES = [0.5 * i for i in range(11)] + [float("inf")]      # |time shift| bins (s) of the per-shift time_shift accuracy (eval only)


def shift_key(lo, hi):
    """Name the stats key of one |time shift| bin.
    ARGS
       lo : bin lower edge (s), float
       hi : bin upper edge (s), float (inf for the last bin)
    Returns
       Key such as 'time_shift_bin/00.5-01.0', str
    """
    return f"time_shift_bin/{lo:04.1f}-{'inf' if hi == float('inf') else f'{hi:04.1f}'}"


def frame_sim(e, a):
    """Mean frame-wise cosine similarity between two embedding sequences.
    ARGS
       e : EEG embeddings, tensor (B, F, d)
       a : audio embeddings, tensor (B, F', d)
    Returns
       Similarity per item, tensor (B,)
    """
    n = min(e.size(1), a.size(1))
    return (F.normalize(e[:, :n].float(), dim=-1) * F.normalize(a[:, :n].float(), dim=-1)).sum(-1).mean(1)


def frame_cos(e, a):
    """Frame-wise cosine similarity between two embedding sequences.
    ARGS
       e : EEG embeddings, tensor (B, F, d)
       a : audio embeddings, tensor (B, F', d)
    Returns
       Similarity per frame (over the shorter length), tensor (B, min(F, F'))
    """
    n = min(e.size(1), a.size(1))
    return (F.normalize(e[:, :n].float(), dim=-1) * F.normalize(a[:, :n].float(), dim=-1)).sum(-1)


def aad_stats(out, mask, windows=(1, 2, 5, 10), fps=50):
    """Count correct AAD decisions (cos(EEG, attended) > cos(EEG, interferer)) per decision-window length.
    ARGS
       out     : cos_att / cos_int (B, F) frame-wise and their *_null mismatched-EEG controls, dict of tensors
       mask    : clips to use, bool tensor (B,)
       windows : decision-window lengths (s), tuple of int
       fps     : embedding frame rate (Hz), int
    Returns
       {aad[_null]_<w>s: (n_correct, n_decisions)}, dict
    """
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
    """Mean frame-wise cosine between every EEG item and every audio item of a group.
    ARGS
       e : EEG embeddings, tensor (B, M, F, d)
       a : audio embeddings, tensor (B, M', F', d)
    Returns
       Similarities, tensor (B, M, M')
    """
    n = min(e.size(2), a.size(2))
    e = F.normalize(e[:, :, :n].float(), dim=-1)
    a = F.normalize(a[:, :, :n].float(), dim=-1)
    return torch.einsum("bitd,bjtd->bij", e, a) / n


def sym_infonce(S, pos_ok, neg_ok, scale):
    """Symmetric InfoNCE over each group: every valid row and column is a softmax cross-entropy with the diagonal as target.
    ARGS
       S      : similarities, row item i vs column item j, diagonal = positive pairs, tensor (B, M, M)
       pos_ok : member exists, bool tensor (B, M)
       neg_ok : off-diagonal pair is a valid negative, bool tensor (B, M, M)
       scale  : inverse temperature, scalar tensor
    Returns
       (mean loss over the groups that have a negative or None, groups used bool tensor (B,))
    """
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
    """Cross-entropy with the positive in column 0 and invalid columns masked out.
    ARGS
       sims  : similarities, column 0 = positive, tensor (N, K)
       valid : column exists, bool tensor (N, K)
       scale : inverse temperature, scalar tensor
    Returns
       Mean loss, scalar tensor
    """
    logits = torch.where(valid, scale * sims, torch.full_like(sims, NEG))
    return F.cross_entropy(logits, torch.zeros(sims.size(0), dtype=torch.long, device=sims.device))


class ContrastiveModule(nn.Module):
    def __init__(self, w_subj2=1.0, init_temp=0.07, w_time_shift=1.0, w_attn_swap=1.0, w_sub_inv=1.0, sub_inv_margin=0.3, w_c3=0.0, c3_same_dt=2.0, add_direction=False, w_direction=0.2, **enc_kwargs):
        """Two-tower encoder plus the learnable temperature and the loss weights.
        ARGS
           w_subj2, w_time_shift, w_attn_swap, w_sub_inv, w_c3 : loss weights (w_c3 = 0 disables C3; w_subj2 is legacy), float
           init_temp     : initial softmax temperature, float
           sub_inv_margin     : sub_inv triplet margin, float
           c3_same_dt    : C3 false-negative window (s), float
           add_direction : add the auxiliary attended-side classifier, bool
           w_direction   : weight of its loss, float
           enc_kwargs    : forwarded to ContrastiveEncoders
        """
        super().__init__()
        self.enc = ContrastiveEncoders(**enc_kwargs)
        self.w_direction = float(w_direction)
        # auxiliary classifier: mean-pooled EEG embedding -> 2 logits (0 = left, 1 = right), labelled (KUL) windows only
        self.dir_head = nn.Sequential(nn.LayerNorm(enc_kwargs.get("d", 256)), nn.Linear(enc_kwargs.get("d", 256), 2)) if add_direction else None
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temp)))
        self.w_subj2 = w_subj2
        self.sub_inv_margin = sub_inv_margin
        self.c3_same_dt = float(c3_same_dt)
        self.tasks = self.TASKS + (("c3",) if w_c3 > 0 else ())          # tasks run by forward_task('all') / the trainer
        self.w_task = dict(time_shift=w_time_shift, attn_swap=w_attn_swap, sub_inv=w_sub_inv, c3=w_c3)

    def audio_layer_weights(self):
        """Return the learned wav2vec2 layer-mix weights ({layer: weight}) or None when the mix is fixed."""
        return self.enc.audio_tower.layer_weights()

    @torch.no_grad()
    def aad_eval(self, b):
        """Score the EEG against the attended and the interfering clean source (legacy eval_aad.py batches).
        ARGS
           b : batch with eeg (B, T, 64), subject (B,), audio_pos (B, N), audio_int (B, N), dict of tensors
        Returns
           cos_att, cos_int (B, F) and their *_null controls (EEG of another anchor, must be ~chance), dict of tensors
        """
        B = b["eeg"].size(0)
        e = self.enc.encode_eeg(b["eeg"], b["subject"])
        a = self.enc.encode_audio(torch.cat([b["audio_pos"], b["audio_int"]]))
        a_att, a_int = a[:B], a[B:]
        en = e.roll(1, 0)
        return dict(cos_att=frame_cos(e, a_att), cos_int=frame_cos(e, a_int),
                    cos_att_null=frame_cos(en, a_att), cos_int_null=frame_cos(en, a_int))

    # ------------------------------------------------------------------ per-pair-type path (pair_dataset batches)
    TASKS = ("time_shift", "attn_swap", "sub_inv")                                # base pair types; the loss divisor is always 3
    # C3 (model.w_c3 > 0): EEG_i vs [attended_j | interferer_j] of the batch; false negatives (own attended source, own interferer
    # duplicates) are masked. Kept out of infonce_loss so checkpoint selection stays comparable; logged as infonce_loss_c3 / acc_c3.
    TASK_SIMS = {"time_shift": ("time_shift +  eeg,att", "time_shift -  eeg,att shifted", "AAD   eeg,interferer"),     # similarity columns each task fills
                 "attn_swap": ("attn_swap -  eeg(B),att",),
                 "sub_inv": ("sub_inv +  eeg,eeg(s')", "sub_inv -  eeg,eeg(s' on B)"),
                 "c3": ()}

    def forward_task(self, b, task, report_aad=True, return_sims=False):
        """Compute the loss and stats of one pair type (or all) on a pair_dataset batch.
        ARGS
           b           : collated batch (see PairDataset.collate), dict of tensors
           task        : 'time_shift' | 'attn_swap' | 'c3' | 'sub_inv', or 'all' for every enabled task with merged stats, str
           report_aad  : also compute the report-only AAD accuracy (time_shift task), bool
           return_sims : also return the per-anchor cosine similarities, bool
        Returns
           (loss, stats {name: (sum, count)}) or with return_sims (loss, stats, sims {column: tensor (B,)});
           loss = w_task * L / 3 so the task losses of a batch can be backpropagated one after the other
        """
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
        zero = self.logit_scale.sum() * 0.0                       # graph-connected zero loss (no anchor has this group)
        sims, stats = {}, {}
        dir_loss = 0.0                                            # aux direction loss (time_shift branch, when the head exists)

        def fill(vals, rows):                                     # (n,) values of the selected rows -> (B,), NaN elsewhere
            out = torch.full((B,), nan, device=dev)
            out[rows] = vals.detach().float()
            return out

        def mean_valid(x, valid):                                 # (n,K) mean over the valid entries of each row
            v = valid.float()
            return (x * v).sum(1) / v.sum(1).clamp(min=1)

        def best_valid(x, valid):                                 # (n,K) max over the valid entries (-2 if none)
            return x.masked_fill(~valid, -2.0).max(1).values

        def stimulus_task(g, eeg_key, rows):                      # attn_swap: EEG members vs audio members of the same stimuli
            valid = g["valid"][rows]
            K1 = valid.size(1)
            e = self.enc.encode_eeg(g[eeg_key][rows].flatten(0, 1), g["subject"][rows].repeat_interleave(K1)).unflatten(0, (valid.size(0), K1))
            a = self.enc.encode_audio(g["audio"][rows].flatten(0, 1)).unflatten(0, (valid.size(0), K1))
            return group_sim(e, a), valid

        if task == "time_shift":                                          # each anchor: itself + 5 time shifts of the same trial
            g = b["time_shift"]
            G = g["eeg"].size(1)
            e = self.enc.encode_eeg(g["eeg"].flatten(0, 1), g["subject"].repeat_interleave(G)).unflatten(0, (B, G))
            a = self.enc.encode_audio(g["audio"].flatten(0, 1)).unflatten(0, (B, G))
            S = group_sim(e, a)                                   # (B,G,G): EEG_i vs audio_j of the anchor's own group
            L, _ = sym_infonce(S, torch.ones(B, G, dtype=torch.bool, device=dev), g["ok"], scale)    # B per-anchor losses -> their mean
            pos0 = S[:, 0, 0]
            if self.dir_head is not None:                         # aux: attended side from every member's EEG (same trial -> same label)
                y = b["direction"]                                # (B,) 0 = L, 1 = R, -1 = unlabelled (SparrKULee: ignored)
                lab = (y >= 0)[:, None].expand(B, G) & g["ok"].any(2)             # labelled anchors, real members only
                logit = self.dir_head(e.mean(2)).float()                           # (B,G,3)
                ce = F.cross_entropy(logit.flatten(0, 1), y.clamp(min=0)[:, None].expand(B, G).reshape(-1), reduction="none").view(B, G)
                n_lab = lab.sum()
                L_dir = (ce * lab).sum() / n_lab.clamp(min=1)                      # zero when nothing is labelled (keeps DDP graph)
                stats["acc_dir"] = (z((logit.argmax(-1) == y[:, None]) & lab), n_lab)                        # L vs R, KUL windows only (chance 0.5)
                stats["loss_dir"] = (L_dir.detach() * n_lab, n_lab)
                dir_loss = self.w_direction * L_dir
            stats["acc_time_shift"] = (z(pos0 > best_valid(S[:, 0, 1:], g["ok"][:, 0, 1:])), B)
            if not self.training and "delta" in g:                # report only: time_shift accuracy per shift bin
                d, okn = g["delta"][:, 1:], g["ok"][:, 0, 1:]
                beat = (pos0[:, None] > S[:, 0, 1:]).float()      # positive beats this shifted audio
                for lo, hi in zip(SHIFT_EDGES[:-1], SHIFT_EDGES[1:]):     # fixed key set on every batch / rank (empty bin: count 0)
                    m = okn & (d >= lo) & (d < hi)
                    stats[shift_key(lo, hi)] = ((beat * m).sum().detach(), m.sum().detach())
            hm, sim_int, aad_ok = b["has_mix"], torch.full((B,), nan, device=dev), pos0.new_zeros(0)
            if (report_aad or return_sims) and hm.any():          # report only: no_grad on detached tensors
                with torch.no_grad():
                    sim_int[hm] = frame_sim(e[:, 0][hm].detach(), self.enc.encode_audio(b["audio_int"][hm]))
                    aad_ok = (1 - pos0[hm].detach()) < (1 - sim_int[hm])
            stats["aad_acc"] = (z(aad_ok), int(aad_ok.numel()))
            sims = {"time_shift +  eeg,att": pos0.detach(), "time_shift -  eeg,att shifted": mean_valid(S[:, 0, 1:], g["ok"][:, 0, 1:]).detach(),
                    "AAD   eeg,interferer": sim_int}
        elif task == "attn_swap":
            g = b["attn_swap"]
            rows = g["valid"][:, 1:].any(1) & g["valid"][:, 0]    # non-KUL anchors with at least one negative stimulus
            srows = g["swap_ok"][:, 0]                            # KUL anchors: swapped-attention group (same subject, other talker of the mixture)
            n, ns = int(rows.sum()), int(srows.sum())
            L, acc_sum, col = zero, 0.0, torch.full((B,), nan, device=dev)
            if n:
                S, valid = stimulus_task(g, "eeg", rows)          # (n,K1,K1): EEG(stimulus i) vs audio(stimulus j)
                neg_ok = valid[:, :, None] & valid[:, None, :] & ~torch.eye(valid.size(1), dtype=torch.bool, device=dev)
                L_old, _ = sym_infonce(S, valid, neg_ok, scale)
                col0 = S[:, 1:, 0]                                # EEG attending another stimulus vs the attended audio
                acc_sum = acc_sum + z(S[:, 0, 0] > best_valid(col0, valid[:, 1:]))
                col[rows] = mean_valid(col0, valid[:, 1:]).detach().float()
                if L_old is not None:
                    L = L_old * n
            n_sw = 0
            if ns:
                # EEG(s, A, t) vs [attended A at t | other talker B at t and at the time_shift shifts]
                K1 = 1 + g["swap_audio"].size(1)
                e = self.enc.encode_eeg(g["eeg"][srows][:, 0], g["subject"][srows])                          # (ns,T',d)
                au = torch.cat([g["audio"][srows][:, :1], g["swap_audio"][srows]], 1)                         # (ns,K1,N)
                a = self.enc.encode_audio(au.flatten(0, 1)).unflatten(0, (ns, K1))
                S = group_sim(e[:, None], a)[:, 0]                                                            # (ns,K1)
                valid = torch.cat([torch.ones(ns, 1, dtype=torch.bool, device=dev), g["swap_ok"][srows]], 1)
                L_sw = masked_ce(S, valid, scale)
                L = L + L_sw * ns
                n_sw = ns
                acc_sum = acc_sum + z(S[:, 0] > best_valid(S[:, 1:], valid[:, 1:]))
                stats["acc_swap"] = (z(S[:, 0] > S[:, 1]), ns)    # pure swap: B at the same time
                col[srows] = mean_valid(S[:, 1:], valid[:, 1:]).detach().float()
            if n + n_sw:
                L = L / (n + n_sw)
                stats["acc_attn_swap"] = (acc_sum, n + n_sw)
            sims = {"attn_swap -  eeg(B),att": col}
            stats.setdefault("acc_attn_swap", (0.0, 0))
            stats.setdefault("acc_swap", (0.0, 0))
        elif task == "c3":                                        # AAD: EEG_i vs [attended_j | interferer_j] of the whole batch
            hm = b["has_mix"]
            n = int(hm.sum())
            if n == 0:
                L = zero
            else:
                g = b["attn_swap"]                                       # member 0 = anchor EEG and its attended audio
                idx = hm.nonzero().squeeze(1)                     # anchors with an interferer (rows of S)
                e = self.enc.encode_eeg(g["eeg"][idx][:, 0], g["subject"][idx])                          # (n,T',d)
                a_att = self.enc.encode_audio(g["audio"][:, 0])                                           # (B,T',d) every anchor's attended audio
                a_int = self.enc.encode_audio(b["audio_int"][idx])                                        # (n,T',d)
                S = torch.cat([group_sim(e[None], a_att[None])[0], group_sim(e[None], a_int[None])[0]], 1)  # (n, B+n)
                A_id, B_id, t0 = b["stim"], b["int_stim"], b["t_start"].float()
                close = lambda x, y, tx, ty: (x[:, None] == y[None, :]) & ((tx[:, None] - ty[None, :]).abs() < self.c3_same_dt)   # same source, nearby time
                att_src = (A_id, t0)                              # column sources: att_j = (A_j, t_j), int_k = (B_k, t_k)
                int_src = (B_id[idx], t0[idx])
                ar = torch.arange(n, device=dev)
                valid = torch.ones(n, B + n, dtype=torch.bool, device=dev)
                own_att = torch.zeros(n, B, dtype=torch.bool, device=dev); own_att[ar, idx] = True
                own_int = torch.eye(n, dtype=torch.bool, device=dev)
                # false negatives: columns whose audio is the anchor's own attended source
                fn_att = close(A_id[idx], att_src[0], t0[idx], att_src[1]) & ~own_att
                fn_int = close(A_id[idx], int_src[0], t0[idx], int_src[1]) & ~own_int
                # duplicates of the anchor's own interferer would count it several times in the denominator
                dup_att = close(B_id[idx], att_src[0], t0[idx], att_src[1]) & ~own_att
                dup_int = close(B_id[idx], int_src[0], t0[idx], int_src[1]) & ~own_int
                valid &= ~torch.cat([fn_att | dup_att, fn_int | dup_int], 1)
                logits = (scale * S).masked_fill(~valid, NEG)
                L = F.cross_entropy(logits, idx)                  # positive of anchor i = its own attended column idx[i]
                s_att, s_int = S[ar, idx], S[ar, B + ar]
                stats["acc_c3"] = (z(s_att > s_int), n)           # AAD decision at the training window length
            stats.setdefault("acc_c3", (0.0, 0))
        else:                                                     # sub_inv: triplets (anchor, +ve_k, -ve_k) per anchor
            g = b["sub_inv"]
            valid = g["valid"]                                    # (B,P): triplet k exists
            rows = valid.any(1)
            n = int(rows.sum())
            if n == 0:
                L = zero
            else:
                v = valid[rows]                                   # (n,P)
                sub_p = g["subject_p"][rows][v]                   # the -ve has the same subject as its +ve
                ea = self.enc.encode_eeg(g["eeg_a"][rows], g["subject_a"][rows])                       # (n,T',d) anchors
                ep = self.enc.encode_eeg(g["eeg_p"][rows][v], sub_p)                                   # (M,T',d) +ves: other subject, same trial
                en = self.enc.encode_eeg(g["eeg_n"][rows][v], sub_p)                                   # (M,T',d) -ves: same subject, other trial
                who = torch.arange(n, device=dev)[:, None].expand_as(v)[v]                             # anchor of each triplet
                s_ap, s_an = frame_sim(ea[who], ep), frame_sim(ea[who], en)                            # mean frame-wise cosine
                trip = F.relu(s_an - s_ap + self.sub_inv_margin)                                            # relu(d(a,+) - d(a,-) + margin), d = 1 - cos
                cnt = torch.zeros(n, device=dev).index_add_(0, who, torch.ones_like(trip))
                L = (torch.zeros(n, device=dev).index_add_(0, who, trip) / cnt).mean()                 # mean over an anchor's triplets, then over anchors
                stats["acc_sub_inv"] = (z(s_ap > s_an), int(trip.numel()))                                  # triplet satisfied (chance 0.5)
                per_anchor = lambda x: torch.zeros(n, device=dev).index_add_(0, who, x.detach().float()) / cnt
                sims = {"sub_inv +  eeg,eeg(s')": fill(per_anchor(s_ap), rows), "sub_inv -  eeg,eeg(s' on B)": fill(per_anchor(s_an), rows)}
            stats.setdefault("acc_sub_inv", (0.0, 0))
        L = zero if L is None else L
        w = self.w_task[task] / len(self.TASKS)                   # divisor stays 3 so enabling C3 does not rescale time_shift/attn_swap/sub_inv
        if task != "c3":                                          # infonce_loss = time_shift + attn_swap + sub_inv only
            stats["infonce_loss"] = ((L * self.w_task[task]).detach() * B, B)    # summed over 3 tasks: count 3B -> weighted mean
        stats[f"infonce_loss_{task}"] = (L.detach() * B, B)
        if return_sims:                                           # fixed key set per batch (NaN when the pair is absent)
            sims = {k: sims[k] if k in sims else torch.full((B,), nan, device=dev) for k in self.TASK_SIMS[task]}
        return w * L + dir_loss, stats, (sims if return_sims else {})

    def forward(self, b, report_aad=True, return_sims=False, task=None):
        """Run one pair type via forward_task, or the legacy joint forward when task is None.
        ARGS
           b           : collated batch, dict of tensors
           report_aad  : also compute the report-only AAD accuracy, bool
           return_sims : also return per-anchor similarities, bool
           task        : see forward_task; None = legacy joint forward, str or None
        Returns
           (loss, stats) or (loss, stats, sims), see forward_task
        """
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
        tm = b.get("time_neg_mask")                          # (B, K) bool when data.n_time_negs_range is set: which time_shift negatives are real
        tmask = [on] * len(negs) if tm is None else [tm[:, k] for k in range(len(negs))]
        sw = sim_slot("eeg_swap", a_pos)
        loss0 = masked_ce(torch.stack([pos0] + neg0s + [sw], 1),
                          torch.stack([on] + tmask + [hs], 1), scale)

        pos2, neg2s = sim_slot("eeg_subj2", a_pos), sim_slot("eeg_subj2_neg", a_pos)
        neg2ts = []
        for n in negs:                                       # time_shift negatives applied to the other subject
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
                 "acc_time_shift": (z(pos0 > torch.where(torch.stack(tmask, 1), torch.stack(neg0s, 1), torch.full_like(torch.stack(neg0s, 1), -2.0)).max(1).values), B),           # time_shift: beats every time-shifted audio
                 "acc_attn_swap": (z((pos0 > sw)[hs]), cnt(hs)),                                # attn_swap: beats the swapped-attention EEG
                 "acc_c3": (z((pos2 > neg2s)[m3]), cnt(m3))}                             # C3: other-subject pos beats other-talker neg
        if not return_sims:
            return loss, stats
        nan = float("nan")
        mask = lambda x, m: torch.where(m, x.detach(), torch.full_like(x, nan))
        sims = {                                   # (B,) cosine similarities, NaN where the pair does not exist
            "time_shift +  eeg,att":          pos0.detach(),                    # also the attended side of AAD
            "time_shift -  eeg,att shifted":  neg0.detach(),
            "attn_swap -  eeg(B),att":       mask(sw, hs),
            "C3 +  eeg(s'),att":      mask(pos2, h2),
            "C3 -t eeg(s'),att shift": mask(neg2t, h2),
            "C3 -  eeg(s' on B),att": mask(neg2s, h2n),
            "AAD   eeg,interferer":   sim_int}
        return loss, stats, sims
