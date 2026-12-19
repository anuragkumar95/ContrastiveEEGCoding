"""
Trainer of the EEG-conditioned target-speaker extractor (single process or DistributedDataParallel).

    trainer = TSETrainer(cfg)    # builds datasets, model (frozen EEG tower of enc_ckpt), optimizer and scheduler from the config
    trainer.train()              # per epoch: train_one_epoch -> validation -> test -> train_eval -> attention maps -> checkpoints

forward_step() is the only place a batch goes through the model (training and evaluation).
Checkpoints in <train.out_dir>: best.pt (highest mean validation SI-SDR), last.pt (resume point), epoch_NNN.pt (every epoch).

Loss (train.loss), SI-SDR is always on the paired (attended) rows:
  sisdr           -SI-SDR
  sisdr+pair_ce   -SI-SDR + BCE of a pair head (EEG vs MIXTURE coupling says paired / unpaired); its sigmoid gates the output (g = 0 gives the mixture).
                  Rows per window: attended (1) and train.n_negs negative EEG windows (zeros | noise | unpaired real EEG), which only feed the BCE
  sisdr+pair_adv  sisdr+pair_ce plus an adversarial term: on the negative rows the output must stay the mixture (+ margin)
  sisdr+nce       (arch m3anet) -SI-SDR + train.loss_w_nce * InfoNCE between the EEG and the audio-mask feature vectors of the batch (train.nce_tau)

wandb (rank 0). train/*: sisdr_att, sisdr_att_correct, sisdr_int, loss, lr, with sisdr+nce loss_nce (InfoNCE, unweighted), and in the pair modes pair_ce, pair_acc, pair_p_real, ...;
every optimizer step, x = step. val/<ds>/*, test/<ds>/*, train_eval/*: sisdr_att, sisdr_att_correct (mean sisdr_att over the windows with sisdr_att > sisdr_int), sisdr_int, sisdri, decision_acc
(share of windows with sisdr_att > sisdr_int, chance 0.5) and the pair-head stats, per dataset (no cross-dataset means); every epoch,
x = epoch (0-based index). the mean val SI-SDR selects best.pt. Images: <split>/attn_map, <split>/scatter_controls, <split>/pair_p_density.
data.batch_size is per GPU; evaluation is sharded over the ranks and all-reduced; wandb, checkpoints and plots are rank 0 only.
Re-running the same command resumes from <out_dir>/last.pt.
"""
import contextlib
import json
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from Data.contrastive_dataset import BalancedSampler
from Data.tse_dataset import NEG_KINDS
from tse_config import TSEConfig
from tse_diagnostics import TSEDiagnostics
from tse_utils import (BASELINES, PAIR_LOSSES, ShardSampler, add_negative_rows, add_unpaired_rows, adv_weight, build_tse, info_nce_loss, make_pairs,
                       map_has_split, si_sdr, to_dev)


@dataclass
class EvalSet:
    """One evaluation dataset (val, test, or a fixed subset of train) and its loader."""
    name: str            # dataset name in a joint map, or the joined names for train_eval
    kind: str            # "val" | "test" | "train_eval"
    ds: Any
    loader: Any = None


class TSETrainer(TSEDiagnostics):
    def __init__(self, cfg: TSEConfig):
        """Build everything from the config and resume from <out_dir>/last.pt when asked.
        ARGS
           cfg : full TSE config, TSEConfig
        """
        t, o = cfg.train, cfg.optim
        assert t.loss in ("sisdr", "sisdr+nce") + PAIR_LOSSES, f"train.loss must be 'sisdr', 'sisdr+nce', 'sisdr+pair_ce' or 'sisdr+pair_adv', got {t.loss!r}"
        assert cfg.enc_ckpt or cfg.arch in BASELINES, "set enc_ckpt (contrastive checkpoint)"
        assert t.sisdr_domain in ("wave", "compressed"), f"train.sisdr_domain must be 'wave' or 'compressed', got {t.sisdr_domain!r}"
        assert t.sisdr_domain == "wave" or cfg.arch == "TRACE", "train.sisdr_domain 'compressed' needs arch TRACE (the model that outputs the power-compressed waveform)"
        assert cfg.arch != "TRACE" or t.loss in ("sisdr",) + PAIR_LOSSES, f"arch TRACE trains with train.loss sisdr, sisdr+pair_ce or sisdr+pair_adv, got {t.loss!r}"
        assert cfg.arch != "neurospex" or t.loss == "sisdr", f"arch neurospex trains on -SI-SDR only (train.loss: sisdr), got {t.loss!r}"
        assert cfg.arch != "m3anet" or t.loss in ("sisdr", "sisdr+nce"), f"arch m3anet trains on -SI-SDR (+ InfoNCE): train.loss sisdr or sisdr+nce, got {t.loss!r}"
        assert t.loss != "sisdr+nce" or cfg.arch == "m3anet", "train.loss sisdr+nce needs arch m3anet (the alignment features)"
        self.cfg = cfg
        self.pair_mode = t.loss in PAIR_LOSSES
        # ---- fixed defaults (not in the config)
        self.score_key = "sisdr"                                         # validation metric (mean over datasets) that selects best.pt
        self.control_modes = ("real", "zeros", "noise", "unpaired")      # EEG conditions of the controls figure
        self.noise_std = 1.0                                             # std of the noise-EEG control
        self.eval_seed = 0                                               # same noise EEG at every epoch
        self.bar_every, self.log_every = 10, int(t.log_every)                          # progress-bar postfix / console line every n micro-batches / steps
        self.fig_dpi = 110
        self.keep_epoch_ckpts = True                                     # also keep epoch_NNN.pt every epoch
        nsx = cfg.arch in BASELINES                                      # the baselines log only these to wandb: scalars (train every step, val / test every epoch) and the CA attention map
        self.wandb_scalars = ("sisdr_att", "sisdr_att_correct", "sisdr_int", "loss", "lr", "loss_sisdr", "loss_nce") if nsx else None
        self.wandb_images = ("attn_map", "scatter_controls") if nsx else None
        self.eval_unpaired = self.pair_mode or nsx                       # val / test items also carry an unpaired EEG window (the 'unpaired' control)
        self.last_path = os.path.join(t.out_dir, "last.pt")
        self.best_path = os.path.join(t.out_dir, "best.pt")
        self.epoch, self.step, self.best_val, self.wandb_id = 0, 0, -1e9, None    # epoch = next epoch to run
        self.map_sets = {}

        self._setup_distributed()
        os.makedirs(t.out_dir, exist_ok=True)
        ck = torch.load(cfg.enc_ckpt, map_location="cpu", weights_only=False) if cfg.enc_ckpt else None     # arch neurospex: no pretrained encoder
        self.enc = cfg.encoder_config(ck["config"] if ck else None)      # data settings = the encoder's (+ this config's overrides)
        del ck
        torch.manual_seed(t.seed)

        self._build_data()
        self._build_diagnostic_sets()
        self._build_model()
        if t.resume and os.path.exists(self.last_path):
            self.load_checkpoint(self.last_path)
        self._init_wandb()
        if self.main:
            json.dump(cfg.to_dict(), open(os.path.join(t.out_dir, "config.json"), "w"), indent=1)
        self.logf = open(os.path.join(t.out_dir, "log.jsonl"), "a") if self.main else None

    # ============================================================ setup
    def _setup_distributed(self):
        """Detect torchrun, init the process group, and set rank / world / device."""
        self.ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1
        if self.ddp:
            self.rank, self.world, self.local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local)
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        else:
            self.rank, self.world, self.local = 0, 1, 0
        self.main = self.rank == 0
        self.device = torch.device(f"cuda:{self.local}" if torch.cuda.is_available() else "cpu")

    def _build_data(self):
        """Create the train dataset and sampler, the val / test / train_eval sets and all DataLoaders."""
        cfg, t, o, d = self.cfg, self.cfg.train, self.cfg.optim, self.enc.data
        self.names = cfg.dataset_names()                                 # data.ds: 'all' -> every dataset of the map
        n_negs = int(t.n_negs) if self.pair_mode else 0                  # negatives per anchor (train only)
        self.train_ds = cfg.build_dataset(self.enc, "train", only=self.names, unpaired=self.pair_mode, n_negs=n_negs)
        self.split_names = {"val": cfg.dataset_names("val_ds"), "test": cfg.dataset_names("test_ds")}
        ds_sets = {"val": [(n, cfg.build_dataset(self.enc, "val", only=[n], unpaired=self.eval_unpaired)) for n in self.split_names["val"]]}
        if map_has_split(cfg.data.map_csv, "test"):
            ds_sets["test"] = [(n, cfg.build_dataset(self.enc, "test", only=[n], unpaired=self.eval_unpaired)) for n in self.split_names["test"]]
        self.A = max(1, int(o.accum_steps))                              # micro-batches per optimizer step
        if d.dataset_weights:
            ds_of = np.array([self.train_ds.m.dataset[r] for r, _ in self.train_ds.anchors])
            wn = [n for n in self.names if n in d.dataset_weights] or self.names
            natural = d.epoch_anchors or len(self.train_ds)
            n_anchors = min(natural, t.steps_per_epoch * d.batch_size * self.world * self.A) if t.steps_per_epoch else natural   # steps_per_epoch is a CAP
            self.train_sampler = BalancedSampler([np.flatnonzero(ds_of == n) for n in wn], [d.dataset_weights.get(n, 1.0) for n in wn],
                                                 n_anchors, self.rank, self.world, t.seed, d.batch_size)
        else:
            self.train_sampler = (DistributedSampler(self.train_ds, self.world, self.rank, shuffle=True, drop_last=True, seed=t.seed)
                                  if self.ddp else None)

        def make(ds, sampler, train):
            return DataLoader(ds, d.batch_size, sampler=sampler, shuffle=train and sampler is None, num_workers=d.num_workers,
                              pin_memory=self.device.type == "cuda", drop_last=train, persistent_workers=d.num_workers > 0)
        shard = lambda ds: ShardSampler(len(ds), self.rank, self.world) if self.ddp else None
        self.train_loader = make(self.train_ds, self.train_sampler, True)
        self.eval_sets = {sp: [EvalSet(n, sp, ds, make(ds, shard(ds), False)) for n, ds in v] for sp, v in ds_sets.items()}
        if t.train_eval_windows > 0:                                     # fixed seeded TRAIN windows evaluated like val / test
            ev_ds = cfg.build_dataset(self.enc, "train", only=self.names, unpaired=self.eval_unpaired, eval_mode=True)
            ev_sub = Subset(ev_ds, sorted(np.random.default_rng(t.seed).permutation(len(ev_ds))[:t.train_eval_windows].tolist()))
            self.eval_sets["train_eval"] = [EvalSet("+".join(self.names), "train_eval", ev_sub, make(ev_sub, shard(ev_sub), False))]
            self.log(f"train_eval: {len(ev_sub)} fixed train windows evaluated like val / test")

    def _build_diagnostic_sets(self):
        """Pick the fixed attention-map trials (rank 0)."""
        self._build_map_sets()

    def _build_model(self):
        """Create the model, optimizer, scheduler, grad scaler and the DDP wrapper."""
        cfg, t, o = self.cfg, self.cfg.train, self.cfg.optim
        self.model = build_tse(cfg, self.enc, self.train_ds.eeg_sr, self.train_ds.audio_sr, self.device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        head = getattr(self.model, "pair_head", None)
        seq_w = [p for n, p in head.named_parameters() if n.startswith("seq_") and p.ndim > 1 and p.requires_grad] \
            if getattr(self.model, "pair_gate", False) and hasattr(head, "seq_fc1") else []      # cos_seq head: own weight decay
        groups = [{"params": [p for p in self.params if all(p is not h for h in seq_w)]}] + ([{"params": seq_w, "weight_decay": o.pair_wd}] if seq_w else [])
        self.opt = torch.optim.AdamW(groups, lr=o.lr, weight_decay=o.wd)
        n_loader = len(self.train_loader) // self.A
        self.spe = min(n_loader, t.steps_per_epoch) if t.steps_per_epoch else n_loader           # optimizer steps per epoch
        total = t.epochs * self.spe
        warm = o.warmup_steps
        floor = min(1.0, o.lr_min / o.lr)                                # the cosine decay never goes below lr_min (as a fraction of lr)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: (s + 1) / warm if s < warm else max(floor, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[o.amp]
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        scaler_on = self.use_amp and o.amp == "fp16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_on) if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=scaler_on)    # torch.amp.GradScaler: torch >= 2.3
        self.net = DDP(self.model, device_ids=[self.local] if self.device.type == "cuda" else None, broadcast_buffers=False,
                       find_unused_parameters=bool(getattr(self.model, "find_unused_parameters", False))) \
            if self.ddp else self.model                                  # trains through `net`, evaluates `model`
        self.log(f"world={self.world} | trainable params {sum(p.numel() for p in self.params) / 1e6:.2f}M | train anchors {len(self.train_ds)} | "
                 f"steps/epoch {self.spe} | " + " | ".join(f"{sp} {[(e.name or sp, len(e.ds)) for e in v]}" for sp, v in self.eval_sets.items()))

    # ============================================================ small helpers
    def log(self, *a):
        """Print on rank 0 only."""
        if self.main:
            tqdm.write(" ".join(str(x) for x in a))

    def _autocast(self):
        """Return the mixed-precision context of the configured dtype."""
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp)

    @contextlib.contextmanager
    def _eval_mode(self):
        """Run the block with the model in eval mode, then restore train mode."""
        self.model.eval()
        try:
            yield
        finally:
            self.model.train()

    # ============================================================ forward / train
    def forward_step(self, mix, eeg, sub, pair=False, mix_rep=1, train=False):
        """Run the model on rows of (mixture, EEG, subject): the single entry point for training and evaluation.
        ARGS
           mix     : mixtures, tensor (R, N)
           eeg     : EEG windows, tensor (R, T, 64)
           sub     : subject ids, tensor (R,)
           pair    : also return the pair-head logits, bool
           mix_rep : the rows are this many copies of the same mixtures (the pair head embeds each mixture once), int
           train   : go through the DDP wrapper (training) instead of the plain module (evaluation), bool
        Returns
           (estimate waveforms float tensor (R, N), complex STFT of the estimate (R, F, T), pair logits float tensor (R,) or None)
        """
        net = self.net if train else self.model
        kw = dict(return_spec=True, return_pair=pair)
        if mix_rep > 1:
            kw["mix_rep"] = mix_rep
        with self._autocast():
            o = net(mix, eeg, sub, **kw)
        return o[0].float(), o[1], (o[2].float() if pair else None)

    def _build_rows(self, b):
        """Turn a batch into the rows of one micro-batch: attended rows plus (pair modes) negative rows, dropping windows without an interferer.
        ARGS
           b : collated TSEDataset batch on the device, dict of tensors
        Returns
           Namespace with mix, eeg, sub, tgt, oth (rows), unp (bool, negative rows), att_rows (bool, attended rows), kind_rows (long or None), w (0.0 if the batch has no valid window, else 1.0)
        """
        dev = self.device
        mix, eeg, sub, tgt, oth, ok, eeg_u, sub_u = make_pairs(b)
        unp_rows, kind_rows, att_rows = None, None, None
        if self.pair_mode:                                               # rows: attended (1), then n_negs negatives (zeros | noise | unpaired EEG), block k = k-th negative of every window
            if "eeg_negs" in b:
                mix, eeg, sub, tgt, oth, ok, unp_rows, kind_rows = add_negative_rows(mix, eeg, sub, tgt, oth, ok, b["eeg_negs"], b["sub_negs"], b["neg_kind"], len(b["mixture"]))
            else:
                mix, eeg, sub, tgt, oth, ok, unp_rows = add_unpaired_rows(mix, eeg, sub, tgt, oth, ok, eeg_u, sub_u, len(b["mixture"]))
            att_rows = torch.zeros(len(mix), dtype=torch.bool, device=dev)
            att_rows[:len(b["mixture"])] = True                          # the attended rows (real EEG): what evaluation scores as 'real'
        w = 1.0
        if ok.any():
            mix, eeg, sub, tgt, oth = mix[ok], eeg[ok], sub[ok], tgt[ok], oth[ok]
            if unp_rows is not None:
                unp_rows, att_rows = unp_rows[ok], att_rows[ok]
                kind_rows = None if kind_rows is None else kind_rows[ok]
        else:                                                            # a rank must still run forward / backward (DDP collectives): zero-weight loss
            w = 0.0
        unp = torch.zeros(len(mix), dtype=torch.bool, device=dev) if unp_rows is None else unp_rows
        if att_rows is None:                                             # no pair mode: every row is an attended (real-EEG) row
            att_rows = torch.ones(len(mix), dtype=torch.bool, device=dev)
        return SimpleNamespace(mix=mix, eeg=eeg, sub=sub, tgt=tgt, oth=oth, unp=unp, att_rows=att_rows, kind_rows=kind_rows, w=w)

    def _train_micro_batch(self, b, ep, boundary):
        """Forward and backward one micro-batch in chunks (gradients accumulate); no optimizer step.
        ARGS
           b        : collated TSEDataset batch, dict of tensors
           ep       : 0-based epoch index, int
           boundary : this micro-batch ends an accumulation cycle (the DDP all-reduce happens on its last backward), bool
        Returns
           Namespace of detached results for logging: loss, l_nce, l_pair, l_adv, sd_att, sd_int, sdr, sdr_int, unp, unp_cmp, att_rows, kind_rows, pair_logit, adv_kind, adv_w, w
        """
        t, m, d, dev, A, pair_mode = self.cfg.train, self.cfg.model, self.enc.data, self.device, self.A, self.pair_mode
        r = self._build_rows(b)
        mix, eeg, sub, tgt, oth, unp, att_rows, kind_rows, w = r.mix, r.eeg, r.sub, r.tgt, r.oth, r.unp, r.att_rows, r.kind_rows, r.w
        unp_cmp = unp if kind_rows is None else unp & (kind_rows >= NEG_KINDS.index("unpaired_locked"))     # real-EEG negatives, comparable to val's unpaired EEG
        paired = ~unp if (~unp).any() else torch.ones_like(unp)          # rows with a separation target: the attended rows
        adv_w = adv_weight(t, ep, self.step, self.spe)
        adv_on = t.loss == "sisdr+pair_adv" and adv_w > 0
        # rows go through the model in chunks, each with its own backward: chunk 0 = paired rows, then the negative rows in minibatches of data.batch_size;
        # every term is normalised by its GLOBAL row count, so the chunks add up to one big forward
        n_rows, n_p = len(mix), int((~unp).sum()) if pair_mode else len(mix)
        bs = max(1, int(d.batch_size))
        chunks = ([(0, n_p)] if n_p > 0 else []) + [(i, min(i + bs, n_rows)) for i in range(n_p, n_rows, bs)]
        n_pair, n_negr = paired.sum().clamp_min(1), unp.sum().clamp_min(1)
        n_cls = int((~unp).any()) + int(unp.any())                       # balanced BCE: paired (1) and negative (0) rows weigh the same class-wise
        lbl_w = torch.where(unp, 1.0 / (n_cls * n_negr), 1.0 / (n_cls * (~unp).sum().clamp_min(1)))
        sd_att_l, sd_int_l, plog_l = {}, {}, {}
        zero = lambda: torch.zeros((), device=dev)
        loss, l_pair, l_adv, l_nce = zero(), zero(), zero(), zero()
        kind_sum, kind_cnt = torch.zeros(len(NEG_KINDS), device=dev), torch.zeros(len(NEG_KINDS), device=dev)
        order = (list(range(1, len(chunks))) + [0]) if (pair_mode and n_p > 0) else list(range(len(chunks)))    # the paired chunk goes LAST: it touches every trainable parameter (DDP)
        for pos, ci in enumerate(order):
            lo, hi = chunks[ci]
            if self.ddp:
                self.net.require_backward_grad_sync = boundary and pos == len(order) - 1      # what DDP.no_sync() sets: all-reduce once, on the last backward of the boundary
            sl = slice(lo, hi)
            est, _, pair_logit_c = self.forward_step(mix[sl], eeg[sl], sub[sl], pair=pair_mode, train=True)
            if t.sisdr_domain == "compressed":                           # score the model's power-compressed estimate against the power-compressed references (no decompression in the loss path)
                est_s, cmp = self.model.last_est_comp.float(), self.model.compress_like
            else:
                est_s, cmp = est, (lambda x, m: x)
            sd_a = si_sdr(est_s, cmp(tgt[sl], mix[sl]))                  # vs the source the EEG indicates
            with torch.no_grad():
                sd_i = si_sdr(est_s, cmp(oth[sl], mix[sl]))              # vs the competing source (report only)
            pm, um = paired[sl], unp[sl]
            loss_c = zero()
            if pm.any():                                                 # separation losses on the PAIRED rows only
                sdr_loss = -sd_a[pm].sum() / n_pair
                loss_c = t.loss_w_sisdr * sdr_loss * w
                if t.loss == "sisdr+nce":                                # M3ANet: + InfoNCE between the EEG and the audio-mask features of this forward
                    nce = info_nce_loss(*self.model.last_aux, t.nce_tau)
                    loss_c = loss_c + t.loss_w_nce * nce * w
                    l_nce = l_nce + nce.detach()
            if adv_on and um.any():                                      # on the negative rows the output must stay the mixture (+ margin); separator NOT detached
                with torch.no_grad():
                    mix_u = mix[sl][um]
                    base_att, base_int = si_sdr(cmp(mix_u, mix_u), cmp(tgt[sl][um], mix_u)), si_sdr(cmp(mix_u, mix_u), cmp(oth[sl][um], mix_u))
                d_att = sd_a[um] - base_att
                d_int = si_sdr(est_s[um], cmp(oth[sl][um], mix_u)) - base_int
                adv_row = F.relu(d_att.abs() - t.adv_margin_db) + F.relu(d_int.abs() - t.adv_margin_db)    # two-sided, per negative row
                l_adv_c = adv_row.sum() / n_negr
                loss_c = loss_c + adv_w * l_adv_c * w
                l_adv = l_adv + l_adv_c.detach()
                if kind_rows is not None:                                # per-kind mean of the adv term, for the log
                    kc = kind_rows[sl][um]
                    kind_sum.index_add_(0, kc, adv_row.detach().float())
                    kind_cnt.index_add_(0, kc, torch.ones_like(kc, dtype=torch.float))
            if pair_mode:                                                # balanced BCE of the paired (1) / negative (0) head
                l_pair_c = (F.binary_cross_entropy_with_logits(pair_logit_c, (~um).float(), reduction="none") * lbl_w[sl]).sum()
                loss_c = loss_c + t.loss_w_ce * l_pair_c * w
                l_pair = l_pair + l_pair_c.detach()
                plog_l[ci] = pair_logit_c.detach()
            self.scaler.scale(loss_c / A).backward()                     # chunks and micro-batches add up to the mean
            loss = loss + loss_c.detach()
            sd_att_l[ci], sd_int_l[ci] = sd_a.detach(), sd_i
        sd_att = torch.cat([sd_att_l[c] for c in sorted(sd_att_l)])      # back in row order
        sd_int = torch.cat([sd_int_l[c] for c in sorted(sd_int_l)])
        pair_logit = torch.cat([plog_l[c] for c in sorted(plog_l)]) if pair_mode else None
        adv_kind = {NEG_KINDS[ki]: kind_sum[ki] / kind_cnt[ki] for ki in torch.unique(kind_rows[unp]).tolist()} \
            if (adv_on and kind_rows is not None and unp.any()) else {}
        return SimpleNamespace(loss=loss, l_nce=l_nce, l_pair=l_pair, l_adv=l_adv, sd_att=sd_att, sd_int=sd_int,
                               sdr=sd_att[paired].mean(), sdr_int=sd_int[paired].mean(), unp=unp, unp_cmp=unp_cmp, att_rows=att_rows,
                               kind_rows=kind_rows, pair_logit=pair_logit, adv_kind=adv_kind, adv_w=adv_w, w=w)

    def _optimizer_step(self):
        """Unscale, clip, and take one optimizer + scheduler step; count it."""
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.optim.clip)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1

    def _step_metrics(self, st):
        """Reduce the step's scalars over the ranks and log them to wandb (rank 0 builds the dict).
        ARGS
           st : results of the last micro-batch, from _train_micro_batch
        Returns
           Logged metrics {name: float} (rank 0) or None
        """
        t, dev, w = self.cfg.train, self.device, st.w
        sd, si = st.sdr.detach().float(), st.sdr_int.float()
        lt, ln = st.loss.detach().float(), st.l_nce.detach().float()
        if self.ddp:                                                     # mean over the ranks that had a valid batch
            v = torch.stack([sd * w, si * w, lt, torch.tensor(w, device=dev), ln * w])      # lt is already weighted by w
            dist.all_reduce(v)
            n_ok = v[3].clamp_min(1.0)
            sd, si, lt, ln = v[0] / n_ok, v[1] / n_ok, v[2] / n_ok, v[4] / n_ok
        if not self.main:
            return None
        with torch.no_grad():                                            # every scalar goes through ONE stacked tensor -> one host sync
            q = {"sisdr": sd, "sisdr_att": sd, "sisdr_int": si, "loss": lt}
            cnt = lambda mk: mk.sum().clamp_min(1)
            if t.loss == "sisdr+nce":                                    # the two terms of the M3ANet loss: -SI-SDR (dB) and the InfoNCE (both unweighted; loss = loss_sisdr + loss_w_nce * loss_nce)
                q["loss_sisdr"], q["loss_nce"] = -sd, ln
            if self.pair_mode:                                           # this rank only
                q["pair_ce"] = st.l_pair.detach()
                if t.loss == "sisdr+pair_adv":
                    q["adv"] = st.l_adv.detach()
                    q.update({f"adv_{kn}": v for kn, v in st.adv_kind.items()})
                    q["adv_weight"] = torch.tensor(float(st.adv_w), device=dev)
                head = self.model.pair_head
                if hasattr(head, "a"):
                    q["pair_a"], q["pair_b"] = head.a.detach(), head.b.detach()
                # same definitions as evaluation: p = sigmoid(logit); pair_acc = (real logit >= 0 and unpaired logit < 0), classes weighted equally
                pl_ = st.pair_logit.detach().float()
                pp_, r_, u_ = torch.sigmoid(pl_), st.att_rows & ~st.unp, st.unp_cmp
                q["pair_p_real"], q["pair_p_unpaired"] = (pp_ * r_).sum() / cnt(r_), (pp_ * u_).sum() / cnt(u_)
                q["pair_acc"] = 0.5 * (((pl_ >= 0) & r_).sum() / cnt(r_) + ((pl_ < 0) & u_).sum() / cnt(u_))
                q["_n_real"], q["_n_unp"] = r_.sum(), u_.sum()
                if st.kind_rows is not None:
                    for ki, kn in enumerate(NEG_KINDS):
                        mk = st.kind_rows == ki
                        q[f"pair_p_neg_{kn}"], q[f"pair_called_paired_neg_{kn}"], q[f"_n_neg_{kn}"] = (pp_ * mk).sum() / cnt(mk), ((pl_ >= 0) & mk).sum() / cnt(mk), mk.sum()
            q["unpaired_sisdr_att"], q["unpaired_sisdr_int"] = (st.sd_att * st.unp_cmp).sum() / cnt(st.unp_cmp), (st.sd_int * st.unp_cmp).sum() / cnt(st.unp_cmp)
            q["_n_unp_cmp"] = st.unp_cmp.sum()
            ok_ = st.att_rows & ~st.unp & (st.sd_att > st.sd_int)       # real-EEG windows where the attended talker was extracted (sisdr_att > sisdr_int)
            q["sisdr_att_correct"], q["_n_correct"] = (st.sd_att * ok_).sum() / cnt(ok_), ok_.sum()
            vals = dict(zip(q, torch.stack([v.float().reshape(()) for v in q.values()]).tolist()))
        lg = {k: v for k, v in vals.items() if not k.startswith("_")}
        lg["lr"] = self.sched.get_last_lr()[0]
        if self.pair_mode and (vals["_n_real"] == 0 or vals["_n_unp"] == 0):         # a class is absent from this step: its stats are undefined
            for k in ("pair_p_real", "pair_p_unpaired", "pair_acc"):
                lg.pop(k)
        for kn in NEG_KINDS:
            if vals.get(f"_n_neg_{kn}", 1) == 0:
                lg.pop(f"pair_p_neg_{kn}")
                lg.pop(f"pair_called_paired_neg_{kn}")
        if vals["_n_correct"] == 0:
            lg.pop("sisdr_att_correct")
        if vals["_n_unp_cmp"] == 0:
            lg.pop("unpaired_sisdr_att")
            lg.pop("unpaired_sisdr_int")
        self.log_wandb("train", {k: v for k, v in lg.items() if k not in ("sisdr", "loss_sisdr")})     # sisdr = sisdr_att, loss_sisdr = -sisdr_att
        return lg

    def train_one_epoch(self, epoch):
        """Train for one epoch (spe optimizer steps) and log train/* to wandb after every step.
        ARGS
           epoch : 0-based epoch index, int
        Returns
           Epoch means of the logged sisdr and loss (rank 0), dict; empty on other ranks
        """
        t = self.cfg.train
        self.train_ds.set_epoch(epoch)
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.net.train()
        run, n = {}, 0
        bar = tqdm(total=self.spe, desc=f"train ep {epoch + 1}/{t.epochs}", disable=not self.main, dynamic_ncols=True, leave=False)
        self.opt.zero_grad(set_to_none=True)
        for it, b in enumerate(self.train_loader):
            if it >= self.spe * self.A:                                  # spe optimizer steps = spe * A micro-batches
                break
            boundary = (it + 1) % self.A == 0                            # this micro-batch ends an accumulation cycle
            st = self._train_micro_batch(to_dev(b, self.device), epoch, boundary)
            if not boundary:
                continue
            self._optimizer_step()
            lg = self._step_metrics(st)
            bar.update(1)
            if lg is None:
                continue
            n += 1
            for k in ("sisdr", "loss"):
                run[k] = run.get(k, 0.0) + (lg[k] - run.get(k, 0.0)) / n
            pair = f", p_acc {lg['pair_acc']:.2f} p_real {lg['pair_p_real']:.2f} p_unp {lg['pair_p_unpaired']:.2f}" if "pair_acc" in lg else ""
            if it % self.bar_every == 0:
                bar.set_postfix_str(f"att {lg['sisdr']:.2f} int {lg['sisdr_int']:.2f} dB{pair}, lr {lg['lr']:.1e}, step {self.step}")
            if self.step % self.log_every == 0:
                tqdm.write(f"ep {epoch} step {self.step} si_sdr {lg['sisdr']:.2f} dB lr {lg['lr']:.2e}" + (f" | train pair: acc {lg['pair_acc']:.3f}" if "pair_acc" in lg else ""))
        bar.close()
        return run

    # ============================================================ evaluate
    @torch.no_grad()
    def _evaluate_set(self, es, epoch, windows=False):
        """Evaluate one set: SI-SDR of the output for the right EEG, its improvement over the mixture, the decision accuracy, and the pair-head stats.
        Every EEG condition of a batch (real, unpaired donor, and with windows=True zeros and noise) goes through ONE forward of the stacked rows.
        ARGS
           es      : evaluation set, EvalSet
           epoch   : 0-based epoch index, int
           windows : also keep the per-window SI-SDR of the EEG controls, bool
        Returns
           Dict of means over the whole set (all-reduced over ranks); with windows / a pair head also 'windows' {mode: ndarray (n, 3)} and 'pair_logits' {real, unpaired: ndarray}
        """
        dev, loader = self.device, es.loader
        max_batches = self.cfg.train.eval_max_batches
        acc = torch.zeros(11, dtype=torch.float64, device=dev)           # sisdr, sisdri, sisdr_int, n, acc, p_real, p_unp, pair_ok, unp_att, unp_int, sisdr_att summed over the windows with sisdr_att > sisdr_int
        W, lg_real, lg_unp = {}, [], []                                  # per-window arrays kept on the device until the end
        gen = torch.Generator(device=dev).manual_seed(self.eval_seed)
        pair_on = bool(getattr(self.model, "pair_gate", False))
        total = min(len(loader), max_batches) if max_batches else len(loader)
        bar = tqdm(total=total, desc=f"{es.kind} {es.name} ep {epoch + 1}", disable=not self.main, dynamic_ncols=True, leave=False)
        with self._eval_mode():
            for i, b in enumerate(loader):
                if max_batches and i >= max_batches:
                    break
                bar.update(1)
                b = to_dev(b, dev)
                ok = b["has_mix"]
                if not ok.any():
                    continue
                mix, tgt, itf = b["mixture"][ok], b["audio_pos"][ok], b["audio_int"][ok]
                B = len(mix)
                eeg, sub = b["eeg"][ok], b["subject"][ok].long()
                conds = [("real", eeg, sub)]
                if "eeg_unp" in b and (pair_on or windows):              # the same mixtures with the UNPAIRED EEG of the triplet (seeded donors)
                    conds.append(("unpaired", b["eeg_unp"][ok], b["subject_unp"][ok].long()))
                if windows:                                              # EEG controls for the controls figure
                    conds += [("zeros", torch.zeros_like(eeg), sub), ("noise", self.noise_std * torch.randn(eeg.shape, device=dev, generator=gen), sub)]
                nc = len(conds)
                est_all, _, pl_all = self.forward_step(mix.repeat(nc, 1) if nc > 1 else mix, torch.cat([c[1] for c in conds]) if nc > 1 else eeg,
                                                       torch.cat([c[2] for c in conds]) if nc > 1 else sub, pair=pair_on, mix_rep=nc)
                est = dict(zip((c[0] for c in conds), est_all.chunk(nc)))
                pl = dict(zip((c[0] for c in conds), pl_all.chunk(nc))) if pair_on else {}
                s, s_int, s_mix = si_sdr(est["real"], tgt), si_sdr(est["real"], itf), si_sdr(mix, tgt)
                row = [s.sum(), (s - s_mix).sum(), s_int.sum(), torch.tensor(float(B), device=dev), (s > s_int).sum()]
                acc[10] += (s * (s > s_int)).sum().double()
                sh = None
                if "unpaired" in est:
                    sh = (si_sdr(est["unpaired"], tgt), si_sdr(est["unpaired"], itf))
                    if pair_on:                                          # the pair head's statistics (no head: only the unpaired SI-SDRs, via sh)
                        row += [torch.sigmoid(pl["real"]).sum(), torch.sigmoid(pl["unpaired"]).sum(), (pl["real"] >= 0).sum() + (pl["unpaired"] < 0).sum(), sh[0].sum(), sh[1].sum()]
                        lg_real.append(pl["real"])
                        lg_unp.append(pl["unpaired"])
                acc[:len(row)] += torch.stack([r.double() for r in row])
                if windows:
                    for name in est:
                        a_, i_ = (s, s_int) if name == "real" else sh if name == "unpaired" else (si_sdr(est[name], tgt), si_sdr(est[name], itf))
                        W.setdefault(name, []).append(torch.stack([a_, i_, s_mix], 1))
                if self.main and i % 10 == 0:
                    bar.set_postfix_str(f"si-sdr {float(acc[0] / acc[3].clamp_min(1)):.2f} dB")
        bar.close()
        if self.ddp:
            dist.all_reduce(acc)
        c = max(float(acc[3]), 1.0)
        a = acc.tolist()
        out = {"loss": -self.cfg.train.loss_w_sisdr * a[0] / c, "sisdr": a[0] / c, "sisdr_att": a[0] / c, "sisdri": a[1] / c, "sisdr_int": a[2] / c,
               "decision_acc": a[4] / c, "n": int(a[3])}
        if a[4] > 0:                                                     # mean SI-SDR of the windows where the attended talker was extracted (undefined when there are none)
            out["sisdr_att_correct"] = a[10] / a[4]
        if pair_on:
            out |= {"pair_acc": a[7] / (2 * c), "pair_p_real": a[5] / c, "pair_p_unpaired": a[6] / c, "unpaired_sisdr_att": a[8] / c, "unpaired_sisdr_int": a[9] / c}
        if (pair_on or windows) and (lg_real or W or self.ddp):          # ONE gather per call; every rank takes part (a rank without batches sends None)
            local = (None if not lg_real else (torch.cat(lg_real).cpu().numpy(), torch.cat(lg_unp).cpu().numpy()),
                     {m: torch.cat(v).cpu().numpy() for m, v in W.items()} if W else None)
            parts = [local]
            if self.ddp:
                parts = [None] * dist.get_world_size()
                dist.all_gather_object(parts, local)
            lgs = [q[0] for q in parts if q[0] is not None]
            if lgs and pair_on:
                out["pair_logits"] = {"real": np.concatenate([q[0] for q in lgs]), "unpaired": np.concatenate([q[1] for q in lgs])}
            if windows:
                ws = [q[1] for q in parts if q[1] is not None]
                if ws:
                    out["windows"] = {m: np.concatenate([q[m] for q in ws if m in q]) for m in ws[0]}
        return out

    def _evaluate(self, split, epoch):
        """Evaluate every dataset of a split, log val / test / train_eval metrics and figures.
        ARGS
           split : val | test | train_eval, str
           epoch : 0-based epoch index, int
        Returns
           {dataset: metrics} (no per-window arrays), dict; empty when the split does not exist
        """
        sets = self.eval_sets.get(split)
        if not sets:
            return {}
        t = self.cfg.train
        self.log(f"[epoch {epoch + 1}/{t.epochs}] {split} starts: {', '.join(f'{e.name} ({len(e.ds)} windows)' for e in sets)}")
        windows = bool(t.controls_plot and split in ("val", "test") and (epoch + 1) % t.controls_every == 0)
        res, ctrl, dens = {}, {}, {}
        for es in sets:
            r = self._evaluate_set(es, epoch, windows)
            wn = r.pop("windows", None)                                  # per-window SI-SDRs of the EEG controls
            if wn is not None:
                ctrl[es.name] = {m: {"sisdr_att": a[:, 0], "sisdr_int": a[:, 1], "sisdr_mix": a[:, 2]} for m, a in wn.items()}
            pl = r.pop("pair_logits", None)                              # per-window logits: for the density figure only
            if pl is not None:
                dens[es.name] = pl
            res[es.name] = r
            self.log(f"[epoch {epoch + 1}/{t.epochs}] {split} {es.name} done: si-sdr att {r['sisdr']:.2f} dB, int {r['sisdr_int']:.2f} dB, si-sdri {r['sisdri']:.2f} dB, "
                     f"decision acc {100 * r['decision_acc']:.1f}% ({r['n']} windows)"
                     + (f" | pair: acc {100 * r['pair_acc']:.1f}%, p_real {r['pair_p_real']:.3f}, p_unpaired {r['pair_p_unpaired']:.3f}" if "pair_acc" in r else ""))
        keys = ("sisdr_att", "sisdr_int", "sisdri", "decision_acc")     # per dataset; sisdr = sisdr_att is not logged
        pair_keys = ("pair_acc", "pair_p_real", "pair_p_unpaired", "unpaired_sisdr_att", "unpaired_sisdr_int")
        metrics = {}
        for n, r in res.items():
            metrics |= {f"{n}/{k}": r[k] for k in keys}
            metrics |= {f"{n}/{k}": r[k] for k in ("sisdr_att_correct",) if k in r}
            metrics |= {f"{n}/{k}": r[k] for k in pair_keys if k in r}
        self.log_wandb(split, metrics, epoch)
        self.split_figures(split, epoch, ctrl, dens)
        return res

    def validation(self, epoch):
        """Validate on every validation dataset (val/*); its mean SI-SDR selects best.pt.
        ARGS
           epoch : 0-based epoch index, int
        Returns
           {dataset: metrics}, dict
        """
        return self._evaluate("val", epoch)

    def test(self, epoch):
        """Evaluate on every test dataset (test/*).
        ARGS
           epoch : 0-based epoch index, int
        Returns
           {dataset: metrics}, dict; empty when the map has no test rows
        """
        return self._evaluate("test", epoch)

    def train_eval(self, epoch):
        """Evaluate a fixed subset of TRAIN windows exactly like val / test (train_eval/*), when train.train_eval_windows > 0.
        ARGS
           epoch : 0-based epoch index, int
        Returns
           {dataset: metrics}, dict; empty when disabled
        """
        return self._evaluate("train_eval", epoch)

    def train(self):
        """Train for cfg.train.epochs (resuming from the loaded epoch): train, validate, test, plot, then checkpoint after each epoch."""
        t = self.cfg.train
        for ep in range(self.epoch, t.epochs):
            t0 = time.time()
            train = self.train_one_epoch(ep)
            rec = dict(epoch=ep, step=self.step, train=train)
            val = self.validation(ep)
            test = self.test(ep)
            tr_eval = self.train_eval(ep)
            rec |= {"val": val} | ({"test": test} if test else {}) | ({"train_eval": tr_eval} if tr_eval else {})
            self.attention_maps(ep)
            score = float(np.mean([r[self.score_key] for r in val.values()]))      # identical on every rank (all-reduced)
            improved = score > self.best_val
            if improved:
                self.best_val = score
            self.epoch = ep + 1
            self.save_checkpoint(self.last_path)
            if self.main and self.keep_epoch_ckpts:
                shutil.copyfile(self.last_path, os.path.join(t.out_dir, f"epoch_{ep + 1:03d}.pt"))
            if improved:
                self.save_checkpoint(self.best_path)
            rec |= dict(score=score, best_val=self.best_val, sec=time.time() - t0)
            if self.main:
                self.log_fusion_window(ep, rec)
                self.logf.write(json.dumps(rec) + "\n")
                self.logf.flush()
                tqdm.write(f"[epoch {ep + 1}/{t.epochs}] val si-sdr {score:.2f} dB (best {self.best_val:.2f}) | {rec['sec'] / 60:.1f} min | saved last.pt"
                           + (" and best.pt" if improved else ""))
            if self.ddp:
                dist.barrier()                                           # rank 0 finished the figures / checkpoints before anyone starts the next epoch
        if self.wandb is not None:
            self.wandb.finish()
        if self.main:
            self.logf.close()
        if self.ddp:
            dist.destroy_process_group()

    # ============================================================ checkpoints
    def save_checkpoint(self, path):
        """Save model (light state dict), optimizer, scheduler, grad scaler, counters, config, encoder checkpoint path and wandb id (rank 0, atomic).
        ARGS
           path : checkpoint file, str
        """
        if not self.main:
            return
        state = dict(model=self.model.light_state_dict(), opt=self.opt.state_dict(), sched=self.sched.state_dict(), scaler=self.scaler.state_dict(),
                     epoch=self.epoch, step=self.step, best_val=self.best_val, config=self.cfg.to_dict(), enc_ckpt=self.cfg.enc_ckpt, wandb_id=self.wandb_id)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)                                  # a crash never leaves a half-written file

    def load_checkpoint(self, path):
        """Restore model, optimizer, scheduler, scaler and counters to continue training where the checkpoint left off.
        ARGS
           path : checkpoint file, str
        """
        r = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_light_state_dict(r["model"])
        self.opt.load_state_dict(r["opt"])
        self.sched.load_state_dict(r["sched"])
        self.scaler.load_state_dict(r["scaler"])
        self.epoch, self.step, self.best_val, self.wandb_id = r["epoch"], r["step"], r["best_val"], r.get("wandb_id")
        self.log(f"resumed at epoch {self.epoch}")

    # ============================================================ wandb
    def _init_wandb(self):
        """Start (or resume) the wandb run on rank 0; a logging failure never stops training."""
        self.wandb = None
        w = self.cfg.wandb
        if not (w.enabled and self.main):
            return
        try:
            import wandb
            self.wandb_id = self.wandb_id or uuid.uuid4().hex[:8]       # wandb.util.generate_id no longer exists in wandb >= 0.30
            trials = {f"{sp}/{n}": v["info"] for (sp, n), v in self.map_sets.items()}
            self.wandb = wandb.init(project=w.project, entity=w.entity, name=w.name, tags=w.tags, id=self.wandb_id, resume="allow",
                                    config=self.cfg.to_dict() | {"attn_map_trials": trials}, dir=self.cfg.train.out_dir)
            wandb.define_metric("train/*", step_metric="step")           # train curves: x = optimizer step
            wandb.define_metric("epoch")
            wandb.define_metric("film/*", step_metric="epoch")           # temporal_film window weights: x = epoch
            for sp in ("val", "test", "train_eval"):                     # eval curves: x = epoch
                wandb.define_metric(f"{sp}/*", step_metric="epoch")
        except Exception as e:
            print(f"!!! wandb init failed, continuing WITHOUT wandb: {e!r}", flush=True)
            self.wandb = None

    def log_wandb(self, prefix, metrics, epoch=None):
        """Log scalar metrics as <prefix>/<name>, on the step axis (train) or the epoch axis (val / test / train_eval).
        ARGS
           prefix  : namespace, e.g. 'train', 'val', str
           metrics : {name: value}, dict
           epoch   : 0-based epoch index; None for per-step train logs, int or None
        """
        if self.wandb_scalars:                                            # only the listed names (the last path part, without the dataset)
            metrics = {k: v for k, v in metrics.items() if k.split("/")[-1] in self.wandb_scalars}
        if self.wandb is not None and metrics:
            self.wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()} | ({"step": self.step} if epoch is None else {"epoch": epoch}))

    def log_fusion_window(self, ep, rec):
        """temporal_film fusion: log the learned EEG window, the depthwise conv weight (C, K): row = feature channel, column = kernel index 1..K (index k+1 = lag 20 k ms). After each epoch: the image (C, K) in
        <out_dir>/fusion_window/epoch_NNN.png (+ the raw weights epoch_NNN.npy) and in wandb as film/window; rec['film_window'] (-> log.jsonl) = per-tap mean / mean |w| / std over the channels.
        ARGS
           ep  : 0-based epoch index, int
           rec : the epoch's log record (filled in place), dict
        """
        fuse = getattr(self.model, "fuse", None)
        if not (self.main and hasattr(fuse, "win")):
            return
        w = fuse.win.weight.detach().float().cpu()[:, 0, :]                          # (C, K)
        rec["film_window"] = dict(mean=w.mean(0).tolist(), abs_mean=w.abs().mean(0).tolist(), std=w.std(0).tolist())
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            d = os.path.join(self.cfg.train.out_dir, "fusion_window")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"epoch_{ep + 1:03d}.npy"), w.numpy())
            C, K = w.shape
            v = float(w.abs().max()) or 1.0
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            im = ax.imshow(w.numpy(), aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")   # (C, K): symmetric colour scale, 0 = white
            ax.set_xticks(range(K))
            ax.set_xticklabels([str(k + 1) for k in range(K)], fontsize=8)
            ax.set(xlabel="kernel index", ylabel="channel", title=f"EEG window weights (C={C}, K={K}), epoch {ep + 1}")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(d, f"epoch_{ep + 1:03d}.png"), dpi=110)
            self.log_figure("film", "window", fig, ep)
            plt.close(fig)
        except Exception as e:                                                      # a plotting failure never stops training
            print(f"!!! fusion window plot failed: {e!r}", flush=True)

    def log_image(self, prefix, key, path, epoch):
        """Log a saved image as <prefix>/<key> on the epoch axis.
        ARGS
           prefix : namespace, str
           key    : image name, str
           path   : PNG file, str
           epoch  : 0-based epoch index, int
        """
        if self.wandb is not None and (not self.wandb_images or key.split("/")[-1] in self.wandb_images):
            import wandb
            self.wandb.log({f"{prefix}/{key}": wandb.Image(path), "epoch": epoch})

    def log_figure(self, prefix, key, fig, epoch):
        """Log a matplotlib figure as <prefix>/<key> on the epoch axis.
        ARGS
           prefix : namespace, str
           key    : image name, str
           fig    : figure, matplotlib Figure
           epoch  : 0-based epoch index, int
        """
        if self.wandb is not None and (not self.wandb_images or key.split("/")[-1] in self.wandb_images):
            import wandb
            self.wandb.log({f"{prefix}/{key}": wandb.Image(fig), "epoch": epoch})
