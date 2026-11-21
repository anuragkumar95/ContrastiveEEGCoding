"""
Trainer for the EEG<->audio contrastive stage (single process or DistributedDataParallel).

    trainer = Trainer(cfg)       # cfg instantiates datasets, model, optimizer, scheduler
    trainer.train()              # n_epochs x (train_one_epoch + run_validation), checkpoints, resume

run_step(batch, train) is the one place a batch goes through the model; train_one_epoch() and
run_validation() both call it.

wandb (rank 0, online): every train step logs train/*, every validation loop logs val/*.
Metrics (same set for train and val, no duplicates):
  loss        contrastive loss
  aad_acc     REPORT ONLY, never in the loss/gradients (separate no_grad pass). Per (eeg, attended, interferer) triplet: 1 iff cos_dist(eeg, att) < cos_dist(eeg, int), mean over triplets
  infonce_loss  total InfoNCE loss (C1 + C2 + C4, weighted)
  acc_c1      C1: positive beats every time-shifted-audio negative
  acc_c2      C2: positive beats the swapped-attention negative
  acc_c4      C4 (triplets): share of (anchor, +ve, -ve) triplets with cos(anchor, +ve) > cos(anchor, -ve); chance 0.5, NOT comparable to the other acc_c*
  acc_c3 / infonce_loss_c3  (only when model.w_c3 > 0) C3 = AAD loss: InfoNCE over the batch's [attended | interferer] audio; acc_c3 = share with cos(att) > cos(int) for the anchor's own pair; acc_c3 = share with att > int. Not in infonce_loss.
  infonce_loss_c1..c4  each pair type's own loss (C1, C2: symmetric InfoNCE over pair_dataset groups; C4: triplet hinge, margin model.c4_margin), summed over the three backward passes of a step and logged once per step; same keys in val
  infonce_loss         weighted mean of the three (the loss that is optimised)
  (train only) lr
"""
import contextlib
import json
import os
import time

import sys
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from config import Config, W2V_PREFIX
from cos_map import render_clusters, render_subject_map, render_subject_report, render_cos_matrix, render_cos_dists, GROUPS, N_SHIFTS
from embed_plot import render_eeg_embeddings
from model.contrastive_loss import frame_sim
from Data.contrastive_dataset import BalancedSampler

METRICS = ("infonce_loss", "aad_acc", "acc_c1", "acc_c2", "acc_c4", "infonce_loss_c1", "infonce_loss_c2", "infonce_loss_c4", "acc_c3", "infonce_loss_c3")   # fixed key set -> single collective


def load_model_state(model, state, freeze_audio=True):
    """Load a checkpoint's model weights; only the frozen backbone may be absent (it is not stored)."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = W2V_PREFIX if freeze_audio else "\0"
    bad = [k for k in missing if not k.startswith(allowed)]
    assert not unexpected and not bad, f"checkpoint mismatch: missing={bad} unexpected={unexpected}"


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._setup_distributed()
        torch.manual_seed(cfg.train.seed + self.rank)
        os.makedirs(cfg.train.out_dir, exist_ok=True)

        # everything below is instantiated from the config
        self.train_ds = cfg.build_pair_dataset("train")
        names = cfg.data.val_datasets or [None]                  # joint map: one validation set (and one set of plots) per dataset
        self.vsets = [SimpleNamespace(name=n or "", ds=cfg.build_pair_dataset("val", only=[n] if n else None), loader=None,
                                      probe=None, pair_set=None, subj_set=None, cluster_set=None) for n in names]
        for vs in self.vsets:
            vs.kind = "val"
        self.val_ds, self._cur = self.vsets[0].ds, self.vsets[0]
        self.tsets = []                                          # test sets (same datasets as validation), only if the map has test rows
        if self._map_has_split("test"):
            self.tsets = [SimpleNamespace(name=n or "", kind="test", loader=None, probe=None, pair_set=None, subj_set=None, cluster_set=None,
                                          ds=cfg.build_pair_dataset("test", only=[n] if n else None)) for n in names]
        self._build_loaders()
        self.model = cfg.build_model(self.train_ds.eeg_sr, self.train_ds.audio_sr, self.train_ds.n_subjects).to(self.device)
        self.dmodel = (DDP(self.model, device_ids=[self.device.index] if self.device.type == "cuda" else None,
                           broadcast_buffers=False) if self.ddp else self.model)
        self.opt = cfg.build_optimizer(self.model)
        self.steps_per_epoch = len(self.train_loader) if not cfg.train.max_steps_per_epoch \
            else min(cfg.train.max_steps_per_epoch, len(self.train_loader))
        self.sched = cfg.build_scheduler(self.opt, cfg.train.epochs * self.steps_per_epoch)
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.optim.amp)
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and cfg.optim.amp == "fp16")

        self.epoch, self.step, self.best_val, self.best_aad = 0, 0, float("inf"), float("-inf")     # epoch = next epoch to run
        self.best_ds = {}                                                        # {dataset: best validation infonce_loss of that dataset} -> best_<dataset>.pt
        self.wandb_id = None
        self.last_path = os.path.join(cfg.train.out_dir, "last.pt")
        self.best_path = os.path.join(cfg.train.out_dir, "best.pt")              # best validation infonce_loss
        self.best_aad_path = os.path.join(cfg.train.out_dir, "best_aad.pt")      # best validation aad_acc
        if cfg.train.resume and os.path.exists(self.last_path):
            self.load_checkpoint(self.last_path)

        self.logf = open(os.path.join(cfg.train.out_dir, "log.jsonl"), "a") if self.main else None
        if self.main:
            json.dump(cfg.to_dict(), open(os.path.join(cfg.train.out_dir, "config.json"), "w"), indent=1)
        self._init_wandb()
        if self.main:
            for vs in self.vsets:
                t = cfg.train
                vs.probe = self._select_probe_items(ds=vs.ds) if t.eeg_embed_plot else None
                vs.pair_set = self._build_pair_set(t.pair_map_anchors, ds=vs.ds) if t.cos_sim_map else None
                vs.subj_set = self._build_subject_set(t.subject_map_n, t.subject_map_windows, ds=vs.ds) if t.subject_map and (not t.subject_map_datasets or vs.name in t.subject_map_datasets) else None
                vs.cluster_set = self._build_cluster_set(t.cluster_points, ds=vs.ds) if t.cluster_plot else None
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.log(f"world={self.world} device={self.device} train_anchors={len(self.train_ds)} "
                 f"val_anchors={ {v.name or 'val': len(v.ds) for v in self.vsets} } "
                 f"test_anchors={ {v.name or 'test': len(v.ds) for v in self.tsets} } trainable_params={n_tr/1e6:.2f}M "
                 f"steps/epoch={self.steps_per_epoch}")

    # ------------------------------------------------------------ setup
    def _map_has_split(self, name):
        d = self.cfg.data
        if d.split_by != "map":
            return False
        import csv
        return any(r["split"] == name for r in csv.DictReader(open(d.map_csv)))

    def _setup_distributed(self):
        self.ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1
        if self.ddp:
            self.rank, self.world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
            local = int(os.environ["LOCAL_RANK"])
            cuda = torch.cuda.is_available()
            if cuda:
                torch.cuda.set_device(local)
            dist.init_process_group("nccl" if cuda else "gloo")
        else:
            self.rank, self.world, local = 0, 1, 0
        self.device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
        self.main = self.rank == 0

    def _build_loaders(self):
        d, seed = self.cfg.data, self.cfg.train.seed
        if d.dataset_weights:                                    # joint training: fixed share of each dataset per epoch
            ds_of = np.array([self.train_ds.m.dataset[r] for r, _ in self.train_ds.anchors])
            names = list(d.dataset_weights)
            groups = [np.flatnonzero(ds_of == n) for n in names]
            assert all(len(g) for g in groups), f"no train anchors for one of {names}"
            self.train_sampler = BalancedSampler(groups, [d.dataset_weights[n] for n in names], d.epoch_anchors or len(self.train_ds),
                                                 self.rank, self.world, seed, d.batch_size)
        else:
            self.train_sampler = (DistributedSampler(self.train_ds, self.world, self.rank, shuffle=True,
                                                     drop_last=True, seed=seed) if self.ddp else None)

        def mk(ds, sampler, train):
            return DataLoader(ds, d.batch_size, sampler=sampler, shuffle=train and sampler is None,
                              num_workers=d.num_workers, pin_memory=self.device.type == "cuda", collate_fn=ds.collate,
                              drop_last=train, persistent_workers=d.num_workers > 0)
        self.train_loader = mk(self.train_ds, self.train_sampler, True)
        for vs in self.vsets:
            vs.loader = mk(vs.ds, DistributedSampler(vs.ds, self.world, self.rank, shuffle=False) if self.ddp else None, False)
        for ts in self.tsets:
            ts.loader = mk(ts.ds, DistributedSampler(ts.ds, self.world, self.rank, shuffle=False) if self.ddp else None, False)
        self.val_loader = self.vsets[0].loader

    def _init_wandb(self):
        """Rank 0 only. Online (wandb default; WANDB_MODE can still override). A resumed job continues its run."""
        self.wandb = None
        w = self.cfg.wandb
        if not (w.enabled and self.main):
            return
        try:
            import wandb
            self.wandb_id = self.wandb_id or wandb.util.generate_id()
            self.wandb = wandb.init(project=w.project, entity=w.entity, name=w.name, tags=w.tags,
                                    id=self.wandb_id, resume="allow", config=self.cfg.to_dict(),
                                    dir=self.cfg.train.out_dir)
            wandb.define_metric("train/*", step_metric="step")
            wandb.define_metric("epoch")
            wandb.define_metric("val/*", step_metric="epoch")        # validation curves: x = epoch, y = metric
            wandb.define_metric("test/*", step_metric="epoch")       # test curves, same x-axis
        except Exception as e:                      # never lose a training job to a logging failure, but say so loudly
            print(f"!!! wandb init failed, continuing WITHOUT wandb logging: {e!r}", flush=True)
            self.wandb = None

    def log(self, *a):
        if self.main:
            print(*a, flush=True)

    def _vk(self):
        """wandb prefix of the set being processed: val (or test), or val/<dataset> for a joint map."""
        k = getattr(self._cur, "kind", "val")
        return f"{k}/{self._cur.name}" if self._cur.name else k

    def _out(self, folder):
        """Output folder for a validation artefact: <out_dir>/<folder>[/<dataset>]."""
        d = os.path.join(self.cfg.train.out_dir, folder, *([self._cur.name] if self._cur.name else []))
        os.makedirs(d, exist_ok=True)
        return d

    def _x(self, prefix=""):
        """x-axis fields of a wandb log call: the global step, plus the epoch for validation logs (val/* is plotted against epoch)."""
        x = {"step": self.step}
        if prefix.startswith(("val", "test")) and getattr(self, "_val_epoch", None) is not None:
            x["epoch"] = self._val_epoch
        return x

    def _wandb_log(self, prefix, metrics):
        if self.wandb is not None:
            self.wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()} | self._x(prefix))

    # ------------------------------------------------------------ stats
    def reduce_stats(self, acc):
        """{name: [sum, count]} -> {name: mean} aggregated over all ranks. One collective, fixed key set."""
        keys = list(acc)
        t = torch.tensor([acc[k] for k in keys], device=self.device, dtype=torch.float64)
        if self.ddp:
            dist.all_reduce(t)
        return {k: (t[i, 0] / t[i, 1]).item() for i, k in enumerate(keys) if t[i, 1] > 0}

    @staticmethod
    def _add(acc, stats):
        for k, (s, n) in stats.items():
            a = acc.setdefault(k, [0.0, 0.0])
            a[0] += float(s)
            a[1] += float(n)

    # ------------------------------------------------------------ one step
    def _to_device(self, x):
        """Move every tensor of a (nested) batch to the device."""
        if torch.is_tensor(x):
            return x.to(self.device, non_blocking=True)
        return {k: self._to_device(v) for k, v in x.items()} if isinstance(x, dict) else x

    def run_step(self, batch, train=True, return_sims=False):
        """One batch of pair_dataset groups. Train: C1..C4 each get their own forward + backward, then one optimizer step.
        Validation: all three pair types in one no-grad pass. Returns {name: (sum, count)} (and the per-anchor cosine
        similarities when return_sims, validation only)."""
        batch = self._to_device(batch)
        if train:
            return self._sequential_step(batch)
        with torch.no_grad():
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.dmodel(batch, return_sims=return_sims, task="all")
        return (out[1], out[2]) if return_sims else out[1]

    def _sequential_step(self, batch):
        """C1, C2, C4 each get their own forward + backward on this batch (grads accumulate, each loss is
        divided by 3), then ONE clip/optimizer/scheduler step: effective batch 3B, all three losses on the same scale. Under DDP the
        gradient all-reduce only happens on the last backward (no_sync before), and C1 is last because its graph touches every
        parameter, which DDP needs on the synchronising pass."""
        order = tuple(t for t in ("c4", "c3", "c2", "c1") if t in self.model.tasks)     # C3 (AAD) only when model.w_c3 > 0; C1 stays last
        self.opt.zero_grad(set_to_none=True)
        stats = {}
        for i, task in enumerate(order):
            ctx = self.dmodel.no_sync() if (self.ddp and i < len(order) - 1) else contextlib.nullcontext()
            with ctx:
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    loss, st = self.dmodel(batch, task=task)[:2]
                self.scaler.scale(loss).backward()
            for k, (a, n) in st.items():
                p = stats.get(k, (0.0, 0.0))
                stats[k] = (p[0] + float(a), p[1] + float(n))
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.clip)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self.step += 1
        return stats

    # ------------------------------------------------------------ loops
    def _bar(self, **kw):
        """Progress bar on rank 0 only; on a non-terminal (slurm log file) it refreshes rarely to keep the log small."""
        tty = sys.stderr.isatty()
        return tqdm(disable=not self.main, dynamic_ncols=True, mininterval=0.5 if tty else 60, leave=kw.pop("leave", True),
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]", **kw)

    def train_one_epoch(self, epoch):
        """One pass over the training anchors. Shows a progress bar; logs train/* to wandb after every step
        (values of that step, reduced over GPUs)."""
        self.train_ds.set_epoch(epoch)
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()
        c = self.cfg.train
        run, cnt = {}, {}                                        # running means of the epoch (bar + returned for the log)
        bar = self._bar(total=self.steps_per_epoch, desc=f"epoch {epoch + 1}/{c.epochs} train")
        for i, batch in enumerate(self.train_loader):
            if c.max_steps_per_epoch and i >= c.max_steps_per_epoch:
                break
            lr = self.opt.param_groups[0]["lr"]                  # lr used for this step
            acc = {}
            self._add(acc, self.run_step(batch, train=True))
            m = self.reduce_stats(acc)                           # collective: every rank calls it
            m["lr"] = lr
            self._wandb_log("train", m)
            for k in ("infonce_loss", "aad_acc", "infonce_loss_c3", "acc_c3"):
                if k in m:
                    n_k = cnt[k] = cnt.get(k, 0) + 1                 # running mean over the steps that produced the key
                    run[k] = run.get(k, 0.0) + (m[k] - run.get(k, 0.0)) / n_k
            post = OrderedDict(loss=f"{run.get('infonce_loss', float('nan')):.3f}", aad=f"{run.get('aad_acc', float('nan')):.3f}")
            if "acc_c3" in run:
                post.update(c3=f"{run.get('infonce_loss_c3', float('nan')):.3f}", c3acc=f"{run['acc_c3']:.3f}")
            post["lr"] = f"{lr:.1e}"
            bar.set_postfix(post, refresh=False)
            bar.update(1)
        bar.close()
        return run                                               # epoch means (train): infonce_loss, aad_acc, and the C3 pair when enabled

    @torch.no_grad()
    def run_validation(self, epoch=None):
        """Mean over the whole validation set (deterministic pairs); returns and logs val/*. With a joint map every dataset in
        data.val_datasets is validated and plotted separately (val/<dataset>/*); the returned infonce_loss is their mean."""
        self._val_epoch = None if epoch is None else epoch + 1             # epochs completed: the x-axis of val/* in wandb
        per = {}
        for vs in self.vsets:
            self._cur = vs
            per[vs.name] = self._validate_one(vs, epoch)
        if epoch is not None and self.main:
            self._cur = SimpleNamespace(name="")                          # weights only: not tied to a validation set
            self._subject_matrix_map(epoch)
        self._cur = self.vsets[0]
        return self._aggregate(per)

    @staticmethod
    def _aggregate(per):
        """{dataset: metrics} -> one dict: the metrics themselves for a single set, else <dataset>/<metric> plus the mean over
        datasets of infonce_loss and aad_acc (the model-selection metrics)."""
        if len(per) == 1:
            return next(iter(per.values()))
        out = {f"{n}/{k}": v for n, m in per.items() for k, v in m.items()}
        for k in ("infonce_loss", "aad_acc", "infonce_loss_c3", "acc_c3"):          # c3 keys exist only when model.w_c3 > 0
            if all(k in m for m in per.values()):
                out[k] = float(np.mean([m[k] for m in per.values()]))
        return out

    @torch.no_grad()
    def run_test(self, epoch=None):
        """Same loop and metrics as run_validation on the test recordings (logged as test/*), without any cluster / similarity /
        embedding / subject maps."""
        if not self.tsets:
            return {}
        self._val_epoch = None if epoch is None else epoch + 1
        per = {}
        for ts in self.tsets:
            self._cur = ts
            per[ts.name] = self._validate_one(ts, epoch=None, desc="test")        # epoch=None: no plots / maps
        self._cur = self.vsets[0]
        return self._aggregate(per)

    def _validate_one(self, vs, epoch=None, desc="validation"):
        self.model.eval()
        want_map = self.cfg.train.cos_sim_map and epoch is not None
        acc, sims, keys = {}, [], []
        nb = min(len(vs.loader), self.cfg.train.val_max_batches or len(vs.loader))
        bar = self._bar(total=nb, desc=f"{desc} {vs.name}".strip(), leave=False)
        for i, batch in enumerate(vs.loader):
            if i >= nb:
                break
            bar.update(1)
            r = self.run_step(batch, train=False, return_sims=want_map)
            if want_map:
                r, sm = r
                sims.append({k: v.float().cpu().numpy() for k, v in sm.items()})
                keys.append(np.stack([batch["row"].numpy(), batch["t_start"].numpy()], 1))
            self._add(acc, r)
        bar.close()
        self.model.train()
        m = self.reduce_stats(acc)
        shift = {k: v for k, v in m.items() if k.startswith("c1_shift/")}        # per-shift C1 accuracy: shown in the plot only,
        m = {k: v for k, v in m.items() if k not in shift}                       # not logged as metrics (wandb / log.jsonl)
        self._wandb_log(self._vk(), m)
        if want_map:
            self._cos_sim_map(epoch, sims, keys, self._pair_matrix() if vs.pair_set is not None else None)
        if epoch is not None and self.main and getattr(vs, "kind", "val") == "val":
            self._shift_plot(shift, epoch)
        if vs.subj_set is not None and epoch is not None:
            self._subject_map(epoch)
        if epoch is not None and self.main and vs.cluster_set is not None:
            self._cluster_plot(epoch)
        if vs.probe is not None and epoch is not None:
            self._plot_eeg_embeddings(epoch)
        return m

    def _shift_plot(self, m, epoch):
        """C1 accuracy vs |time shift| (share of shifted-audio negatives the positive beats, binned by shift): one line per validation
        epoch so far (older epochs faded), saved to <out_dir>/c1_shift[/<dataset>]/epoch_NNN.png and logged to wandb."""
        from model.contrastive_loss import SHIFT_EDGES, shift_key
        pts = [(lo + (0.25 if hi == float("inf") else (hi - lo) / 2), m[shift_key(lo, hi)])        # (bin centre, accuracy)
               for lo, hi in zip(SHIFT_EDGES[:-1], SHIFT_EDGES[1:]) if shift_key(lo, hi) in m]
        if not pts:
            return
        hist = self.__dict__.setdefault("_shift_hist", {}).setdefault(self._cur.name, {})
        hist[epoch + 1] = pts
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        last = max(hist)
        for e, p in sorted(hist.items()):
            x, y = zip(*p)
            ax.plot(x, y, "-o", ms=3, lw=2 if e == last else 1, alpha=1.0 if e == last else 0.15 + 0.5 * e / last,
                    color="C3" if e == last else "C0", label=f"epoch {e}" if e == last else None)
        ax.set_xlabel("|time shift| of the negative audio (s), bin centre")
        ax.set_ylabel("share of negatives the positive beats")
        ax.set_title(f"C1 accuracy vs time shift ({self._cur.name or 'val'}), epoch {epoch + 1}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        stem = os.path.join(self._out("c1_shift"), f"epoch_{epoch + 1:03d}")
        fig.savefig(stem + ".png", dpi=110)
        plt.close(fig)
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{self._vk()}/c1_shift_plot": wandb.Image(stem + ".png")} | self._x("val"))

    def _build_subject_set(self, n, w, ds=None):
        """Fixed validation windows for the subject map: up to n subjects x about w windows each (loaded once, kept as float16).
        Windows are non-overlapping (seg_s apart) and spread evenly over the subject's validation recordings (quota per recording,
        evenly spaced inside it). Inside every recording the earlier half of the chosen windows is half 0 and the later half is
        half 1: the two halves of a subject never share a window."""
        ds = ds or self.val_ds
        rng = np.random.default_rng(2)
        slots = {}
        for i, (row, t) in enumerate(ds.anchors):
            slots.setdefault(row, []).append((t, i))
        picks = {}
        for sname in ds.subjects:
            per = []
            for r in (r for r in ds.by_sub[sname] if r in slots):
                sel, last = [], -1e9
                for t, i in sorted(slots[r]):
                    if t - last >= ds.seg_s - 1e-6:
                        sel.append(i); last = t
                per.append(sel)
            order = sorted(range(len(per)), key=lambda j: len(per[j]))
            quota, left, remaining = {}, len(per), w
            for j in order:                                            # water-filling: short recordings give all, the rest share
                quota[j] = min(len(per[j]), remaining // left)
                remaining -= quota[j]; left -= 1
            chosen = []
            for j, sel in enumerate(per):
                q = quota.get(j, 0)
                if q:
                    idx = np.unique(np.round(np.linspace(0, len(sel) - 1, q)).astype(int))
                    h = len(idx) // 2
                    chosen += [(sel[k], int(m >= h)) for m, k in enumerate(idx)]
            if sum(h == 0 for _, h in chosen) >= 2 and sum(h == 1 for _, h in chosen) >= 2:
                picks[sname] = chosen
        subs = sorted(rng.permutation(sorted(picks))[:n].tolist())
        eeg, owner, half = [], [], []
        for k, sname in enumerate(subs):
            for i, h in picks[sname]:
                eeg.append(ds._eeg(ds.anchors[i][0], ds.anchors[i][1]).half()); owner.append(k); half.append(h)
        return dict(eeg=torch.stack(eeg), owner=np.array(owner), half=np.array(half), subjects=subs,
                    ids=torch.tensor([ds.sub_id[x] for x in subs]))

    @torch.no_grad()
    def _subject_map(self, epoch):
        """Subject information in the EEG embedding. Every window is encoded (with its own subject's embedding) and time-pooled; each
        subject's windows (about subject_map_windows, across its validation recordings) are split into two disjoint halves and
        averaged to ONE embedding per half. S[i, j] = cosine(mean of subject i's half 0, mean of subject j's half 1):
        diagonal = same subject, different windows. Strong diagonal + weak off-diagonal = the embedding carries subject information;
        strong off-diagonal too = it does not (everything looks alike). Also: subject classification accuracy (nearest half-0 mean
        for a half-1 mean) with chance levels, and the same accuracy when a query averages only k windows."""
        S_, dev, enc = self._cur.subj_set, self.device, self.model.enc
        own, half, ids, Z = S_["owner"], S_["half"], S_["ids"][S_["owner"]], []
        self.model.eval()
        try:
            for k in range(0, len(own), 64):
                with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    e = enc.encode_eeg(S_["eeg"][k:k + 64].to(dev).float(), ids[k:k + 64])
                Z.append(torch.nn.functional.normalize(e.float().mean(1), dim=-1).cpu())
        finally:
            self.model.train()
        Z = torch.cat(Z).numpy()
        N = len(S_["subjects"])
        unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
        A = unit(np.stack([Z[(own == k) & (half == 0)].mean(0) for k in range(N)]))          # (N, d) one embedding per subject
        B = unit(np.stack([Z[(own == k) & (half == 1)].mean(0) for k in range(N)]))
        S = A @ B.T                                                                       # (N, N): rows half 0, columns half 1
        eye = np.eye(N, dtype=bool)
        diag, offd = float(S[eye].mean()), float(S[~eye].mean())
        pred = S.argmax(1)
        acc = float((pred == np.arange(N)).mean())
        top5 = float((np.argsort(-S, 1)[:, :min(5, N)] == np.arange(N)[:, None]).any(1).mean())
        rng = np.random.default_rng(0)
        shuf = np.array([(pred == rng.permutation(N)).mean() for _ in range(200)])           # accuracy with the subject labels shuffled
        nb = [int(((own == k) & (half == 1)).sum()) for k in range(N)]
        kmax = min(nb)
        ks = sorted({k for k in (1, 2, 5, 10, 25, kmax) if k <= kmax})
        acc_k = []
        for k in ks:                                                                      # query = mean of k random half-1 windows
            ok = []
            for r in range(20):
                for s in range(N):
                    w = Z[(own == s) & (half == 1)]
                    q = unit(w[rng.choice(len(w), k, replace=False)].mean(0))
                    ok.append(int((A @ q).argmax() == s))
            acc_k.append(float(np.mean(ok)))
        chance = 1.0 / N
        win = int(np.mean([(own == k).sum() for k in range(N)]))
        d = self._out("subject_maps")
        stem = os.path.join(d, f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", S=S, subjects=np.array(S_["subjects"]), diag=diag, offdiag=offd, acc=acc, top5=top5,
                            chance=chance, shuffled_mean=shuf.mean(), shuffled_std=shuf.std(), ks=np.array(ks), acc_k=np.array(acc_k))
        note = (f"{N} subjects x ~{win} windows | diag {diag:.3f}  offdiag {offd:.3f}  gap {diag - offd:.3f} | "
                f"subject accuracy {acc:.3f} (top-5 {top5:.3f}) vs chance {chance:.3f}, shuffled labels {shuf.mean():.3f}+-{shuf.std():.3f}")
        fig = render_subject_report(S, ks, acc_k, chance, shuf.mean(), shuf.std(),
                                    f"subject information in the EEG embedding (held-out trials), epoch {epoch} (step {self.step})", note)
        fig.savefig(stem + ".png", dpi=110, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{self._vk()}/subject_map": wandb.Image(stem + ".png")} | self._x("val"))

    @torch.no_grad()
    def _subject_matrix_map(self, epoch):
        """NxN cosine similarity between the flattened per-subject Subject-Layer matrices (their learnt deviation W_s from the
        identity, since M_s = I + W_s). Structure here = subjects are being encoded in the matrices; ~uniform = they are not."""
        t = self.model.enc.eeg_tower
        w = t.subj_w if getattr(t, "subj_w", None) is not None else getattr(t, "subj_emb", None)      # matrices W_s or embeddings e_s
        if w is None:
            return
        W = torch.nn.functional.normalize(w.detach().float().reshape(w.size(0), -1), dim=-1).cpu().numpy()
        S = W @ W.T
        inv = {i: s.replace("sub-", "") for s, i in self.train_ds.sub_id.items()}
        names = [inv[i] for i in range(len(S))]
        off = S[~np.eye(len(S), dtype=bool)]
        d = self._out("subject_matrix_maps")
        stem = os.path.join(d, f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", S=S, subjects=np.array(names))
        fig = render_subject_map(S, names, f"cosine similarity of the per-subject matrices W_s, epoch {epoch} (step {self.step})",
                                 f"off-diagonal mean {off.mean():.3f}, std {off.std():.3f}", axis="subject", cbar="cosine(W_s, W_s')", clip_diag=True, ticks=False)
        fig.savefig(stem + ".png", dpi=110, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{self._vk()}/subject_matrix_map": wandb.Image(stem + ".png")} | self._x("val"))

    @staticmethod
    def _short_trial(t):
        import re
        m = re.search(r"ses-\D*(\d+)\W+run-(\d+)", str(t))
        return f"s{m.group(1)}r{m.group(2)}" if m else str(t)[-8:]

    def _build_cluster_set(self, n, ds=None):
        """~n validation windows, spread evenly over subjects and trials: every (subject, trial) recording gets the same number of
        windows (when there are more recordings than n, recordings are taken round-robin over subjects). Loaded once."""
        ds, rng = ds or self.val_ds, np.random.default_rng(3)
        slots = {}
        for i, (row, _) in enumerate(ds.anchors):
            slots.setdefault(row, []).append(i)
        by_sub = {}
        for r in slots:
            by_sub.setdefault(ds.m.subject[r], []).append(r)
        for s in by_sub:
            rng.shuffle(by_sub[s])
        n_rows = len(slots)
        if n_rows > n:                                            # one window per recording, round-robin over subjects
            rows = [by_sub[s][k] for k in range(max(map(len, by_sub.values()))) for s in sorted(by_sub) if len(by_sub[s]) > k][:n]
            k_per = 1
        else:
            rows, k_per = [r for s in sorted(by_sub) for r in by_sub[s]], int(np.ceil(n / n_rows))
        idx = [int(i) for r in rows for i in rng.permutation(slots[r])[:k_per]]
        idx = [idx[j] for j in np.sort(rng.permutation(len(idx))[:n])]
        eeg, sid, subj, trial, stim = [], [], [], [], []
        stim_ids = {}
        for i in idx:
            row, slot = ds.anchors[i]
            eeg.append(ds._eeg(row, slot))
            sid.append(ds.sub_id[ds.m.subject[row]])
            subj.append(str(ds.m.subject[row]).replace("sub-", ""))
            trial.append(self._short_trial(ds.m.trial[row]))
            key = (ds.m.stim[row], float(slot))                  # same stimulus at the same time stamp -> same stimulus label
            stim.append(f"A{stim_ids.setdefault(key, len(stim_ids))}")
        return dict(eeg=torch.stack(eeg), sid=torch.tensor(sid), labels={"subject": subj, "trial": trial, "stimulus (+time)": stim})

    @torch.no_grad()
    def _cluster_plot(self, epoch):
        """2-D t-SNE (PCA fallback) of the time-pooled EEG embeddings of the fixed cluster windows, drawn three times with
        subject / trial / stimulus labels."""
        C, dev, enc, Z = self._cur.cluster_set, self.device, self.model.enc, []
        self.model.eval()
        try:
            for k in range(0, len(C["sid"]), 32):
                with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    e = enc.encode_eeg(C["eeg"][k:k + 32].to(dev), C["sid"][k:k + 32])
                Z.append(e.float().mean(1).cpu())
        finally:
            self.model.train()
        Z = torch.nn.functional.normalize(torch.cat(Z), dim=-1).numpy()
        try:
            from sklearn.manifold import TSNE
            xy = TSNE(2, perplexity=min(30, max(5, len(Z) // 4)), init="pca", random_state=0).fit_transform(Z)
            how = "t-SNE"
        except Exception:
            from sklearn.decomposition import PCA
            xy, how = PCA(2).fit_transform(Z), "PCA"
        d = self._out("clusters")
        stem = os.path.join(d, f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", xy=xy, emb=Z.astype(np.float16), **{k.split()[0]: np.array(v) for k, v in C["labels"].items()})
        fig = render_clusters(xy, C["labels"], f"{how} of {len(Z)} pooled EEG embeddings (held-out trials), epoch {epoch} (step {self.step})")
        fig.savefig(stem + ".png", dpi=130, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{self._vk()}/clusters": wandb.Image(stem + ".png")} | self._x("val"))

    def _build_pair_set(self, n, ds=None):
        """N fixed random validation anchors, each with up to 5 positive and 5 negative pairs (loaded once):
          +ve (5): own EEG | EEG of up to 4 other subjects who attended the same audio at the same time      (C1+, C3+)
          -ve (3, each the MEAN over up to K=N_SHIFTS instances):
                   own EEG with the audio shifted by K different delta (Time_shift)                           (C1-)
                   own subject's EEG while listening to K different interferers (Attn_Swap)                   (C2-)
                   K other-subject EEG windows while listening to an interferer (Subj_swap)                   (C3-)
        Missing partners (e.g. few subjects in the split) stay None and are drawn grey. All pairs share the anchor's
        attended audio window at the same time stamp, so each negative differs from its positive in one factor."""
        ds, rng, out = ds or self.val_ds, np.random.default_rng(1), []
        ok = lambda x, stim, t: (x, stim) in ds.row_of and ds.m.usable_s[ds.row_of[(x, stim)]] >= t + ds.seg_s
        # random anchors among those with as many other-subject positives as the split can offer (up to 4)
        recs, seen = [], set()
        for i, (row, slot) in enumerate(ds.anchors):
            s, A, t = ds.m.subject[row], ds.m.stim[row], float(slot)
            if (A, slot) in seen or not ds.interferer_candidates(row, t):
                continue
            seen.add((A, slot))
            recs.append((i, sum(1 for x in ds.users[A] if x != s and ok(x, A, t))))
        want = min(4, max(n_ for _, n_ in recs))
        eligible = [i for i, n_ in recs if n_ >= want]
        by_sub = {}                                               # one row per subject first, repeats only if < n subjects
        for i in rng.permutation(eligible):
            by_sub.setdefault(ds.m.subject[ds.anchors[i][0]], []).append(int(i))
        subs = sorted(by_sub)
        order = [by_sub[x][k] for k in range(max(map(len, by_sub.values()))) for x in subs if len(by_sub[x]) > k]
        for i in order:
            row, slot = ds.anchors[i]
            s, A, t = ds.m.subject[row], ds.m.stim[row], float(slot)
            others = [x for x in ds.users[A] if x != s and ok(x, A, t)]
            cands = ds.interferer_candidates(row, t)
            pos_x = [others[j] for j in rng.permutation(len(others))[:4]]
            Bs = [cands[j] for j in rng.permutation(len(cands))[:N_SHIFTS]]                       # up to K interferers, same subject
            sw = [(x, b) for b in cands for x in ds.users[b] if x != s and ok(x, b, t)]            # other subjects on any interferer
            sw = [sw[j] for j in rng.permutation(len(sw))[:N_SHIFTS]]
            deltas = [ds._delta(rng, t, ds.m.usable_s[row]) for _ in range(N_SHIFTS)]
            eeg = lambda who, stim: ds._eeg(ds.row_of[(who, stim)], t)
            out.append(dict(
                subject=s,
                sid=dict(pos=[ds.sub_id[s]] + [ds.sub_id[x] for x in pos_x], swap=[ds.sub_id[s]] * len(Bs), subj_swap=[ds.sub_id[x] for x, _ in sw]),
                audio=[torch.from_numpy(ds._wav(row, t + d)) for d in [0.0] + deltas],   # attended audio at 0 and K shifts
                eeg_pos=[eeg(s, A)] + [eeg(x, A) for x in pos_x],
                eeg_swap=[eeg(s, b) for b in Bs],
                eeg_subj_swap=[eeg(x, b) for x, b in sw]))
            if len(out) == n:
                break
        return out

    @torch.no_grad()
    def _pair_matrix(self):
        """(n_anchors, 8) cosine similarities of every pair of the fixed pair set; NaN where the pair does not exist."""
        self.model.eval()
        M = np.full((len(self._cur.pair_set), 8), np.nan, dtype=np.float32)
        try:
            enc, dev = self.model.enc, self.device
            emb_e = lambda xs, ids: enc.encode_eeg(torch.stack(xs).to(dev), torch.tensor(ids)) if xs else None
            for r, p in enumerate(self._cur.pair_set):
                with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    a = enc.encode_audio(torch.stack(p["audio"]).to(dev))                          # (1+K, F, d)
                    e = emb_e(p["eeg_pos"] + p["eeg_swap"] + p["eeg_subj_swap"], p["sid"]["pos"] + p["sid"]["swap"] + p["sid"]["subj_swap"])                  # all EEG windows of the anchor
                k, ns = len(p["eeg_pos"]), len(p["eeg_swap"])
                sim = lambda ei, ai: float(frame_sim(e[ei:ei + 1], a[ai:ai + 1]))
                for c in range(k):
                    M[r, c] = sim(c, 0)                                   # +ve: own / other subjects, attended audio
                M[r, 5] = np.mean([sim(0, j) for j in range(1, a.size(0))])        # -ve Time_shift: mean over K shifted audios
                if ns:
                    M[r, 6] = np.mean([sim(k + j, 0) for j in range(ns)])           # -ve Attn_Swap: mean over interferers
                if p["eeg_subj_swap"]:
                    M[r, 7] = np.mean([sim(k + ns + j, 0) for j in range(len(p["eeg_subj_swap"]))])   # -ve Subj_swap: mean over other subjects
        finally:
            self.model.train()
        return M

    def _select_probe_items(self, n=2, ds=None):
        """Three fixed validation anchors (different subject and stimulus, with a mixture), loaded once so the
        same signals are plotted after every epoch (validation pairs are deterministic)."""
        ds = ds or self.val_ds
        N, picked, seen = len(ds), [], set()
        for k in range(4 * n):                                    # spread over the set, skip repeats of subject/stimulus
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
    def _plot_eeg_embeddings(self, epoch):
        """EEG embeddings of the probe signals + frame-wise cosine to attended / interferer audio (rank 0 only)."""
        self.model.eval()
        try:
            dev, enc, out = self.device, self.model.enc, []
            for pr in self._cur.probe:
                it = pr["item"]
                with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    e = enc.encode_eeg(it["stim_eeg_s"][:1].to(dev), torch.tensor([int(it["subject"])]))
                    a = enc.encode_audio(torch.stack([it["stim_audio"][0], it["audio_int"]]).to(dev))
                n = min(e.size(1), a.size(1))
                cn = lambda x, y: (torch.nn.functional.normalize(x.float(), dim=-1) * torch.nn.functional.normalize(y.float(), dim=-1)).sum(-1)
                out.append(dict(eeg_emb=e[0, :n].float().cpu().numpy(), audio_emb=a[0, :n].float().cpu().numpy(), cos_att=cn(e[0, :n], a[0, :n]).cpu().numpy(),
                                cos_int=cn(e[0, :n], a[1, :n]).cpu().numpy(), label=pr["label"]))
        finally:
            self.model.train()
        d = self._out("eeg_embeddings")
        stem = os.path.join(d, f"epoch_{epoch:03d}")
        np.savez_compressed(stem + ".npz", **{f"eeg_emb_{j}": o["eeg_emb"].astype(np.float16) for j, o in enumerate(out)},
                            labels=np.array([o["label"] for o in out]))
        fig = render_eeg_embeddings(out, title=f"EEG embeddings of 2 fixed validation signals, epoch {epoch} (step {self.step})")
        fig.savefig(stem + ".png", dpi=100, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{self._vk()}/eeg_embeddings": wandb.Image(stem + ".png")} | self._x("val"))

    def _cos_sim_map(self, epoch, sims, keys, pair_matrix=None):
        """Gather per-anchor similarities from all ranks, drop sampler-padding duplicates, save + log the map."""
        local = ({k: np.concatenate([s[k] for s in sims]) for k in sims[0]}, np.concatenate(keys)) if sims else ({}, None)
        parts = [local]
        if self.ddp:
            parts = [None] * self.world
            dist.all_gather_object(parts, local)
        if not self.main:
            return
        parts = [p for p in parts if p[1] is not None]
        names = list(parts[0][0])
        K = np.concatenate([p[1] for p in parts])
        S = {k: np.concatenate([p[0][k] for p in parts]) for k in names}
        _, first = np.unique(K, axis=0, return_index=True)              # one row per (trial, start time)
        order = first[np.lexsort((K[first, 1], K[first, 0]))]           # natural order: trial, then time
        S = {k: v[order] for k, v in S.items()}
        d = self._out("cos_sim_maps")
        stem = os.path.join(d, f"epoch_{epoch:03d}")
        extra = dict(pair_matrix=pair_matrix, pair_subjects=np.array([str(p['subject']) for p in self._cur.pair_set])) if pair_matrix is not None else {}
        np.savez_compressed(stem + ".npz", row=K[order, 0], t_start=K[order, 1], **{k.strip(): v for k, v in S.items()}, **extra)
        import matplotlib.pyplot as plt
        ttl = f"epoch {epoch} (step {self.step})"
        figs = {"dist": render_cos_dists(S, f"validation cosine similarity distributions, {ttl}")}
        if pair_matrix is not None:
            figs["matrix"] = render_cos_matrix(pair_matrix, [p["subject"] for p in self._cur.pair_set],
                                               f"cosine similarity per subject, {ttl}")
        for name, fig in figs.items():
            fig.savefig(f"{stem}_{name}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
            if self.wandb is not None:
                import wandb
                self.wandb.log({f"{self._vk()}/cos_sim_{name}": wandb.Image(f"{stem}_{name}.png")} | self._x("val"))

    def train(self):
        for epoch in range(self.epoch, self.cfg.train.epochs):
            t0 = time.time()
            train = self.train_one_epoch(epoch)
            val = self.run_validation(epoch)
            test = self.run_test(epoch)
            self.epoch = epoch + 1
            if val["infonce_loss"] < self.best_val:
                self.best_val = val["infonce_loss"]
                self.save_checkpoint(self.best_path)
            if val["aad_acc"] > self.best_aad:
                self.best_aad = val["aad_acc"]
                self.save_checkpoint(self.best_aad_path)
            for k, v in val.items():                                       # joint map: best checkpoint of each dataset's own val infonce_loss
                if k.endswith("/infonce_loss") and v < self.best_ds.get(k.split("/")[0], float("inf")):
                    self.best_ds[k.split("/")[0]] = v
                    self.save_checkpoint(os.path.join(self.cfg.train.out_dir, f"best_{k.split('/')[0]}.pt"))
            self.save_checkpoint(self.last_path)
            self.save_checkpoint(os.path.join(self.cfg.train.out_dir, f"epoch_{epoch + 1:03d}.pt"))     # every epoch is kept
            rec = dict(epoch=epoch, step=self.step, train=train, val=val, test=test, best_val=self.best_val, best_aad=self.best_aad, best_ds=self.best_ds,
                       sec=time.time() - t0)
            if self.main:
                tqdm.write(f"epoch {epoch + 1}/{self.cfg.train.epochs} | val " + " ".join(f"{k} {v:.4f}" for k, v in val.items() if "c1_shift" not in k)
                           + (" | test " + " ".join(f"{k} {v:.4f}" for k, v in test.items() if "c1_shift" not in k) if test else "")
                           + f" | best loss {self.best_val:.4f} best aad {self.best_aad:.4f}" + "".join(f" best {n} {v:.4f}" for n, v in self.best_ds.items()) + f" | {rec['sec'] / 60:.1f} min", file=sys.stdout)
                self.logf.write(json.dumps(rec) + "\n")
                self.logf.flush()
        if self.wandb is not None:
            self.wandb.finish()
        if self.ddp:
            dist.destroy_process_group()

    # ------------------------------------------------------------ checkpoints
    def save_checkpoint(self, path):
        """Model (without the frozen backbone), optimizer, scheduler, grad scaler, counters, wandb id and config."""
        if not self.main:
            return
        skip = W2V_PREFIX if self.cfg.model.freeze_audio else "\0"
        ck = dict(model={k: v for k, v in self.model.state_dict().items() if not k.startswith(skip)},
                  opt=self.opt.state_dict(), sched=self.sched.state_dict(), scaler=self.scaler.state_dict(),
                  epoch=self.epoch, step=self.step, best_val=self.best_val, best_aad=self.best_aad, best_ds=self.best_ds, wandb_id=self.wandb_id,
                  config=self.cfg.to_dict())
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)               # atomic: a crash never leaves a half-written file

    def load_checkpoint(self, path):
        """Restore everything needed to continue training exactly where the checkpoint left off."""
        ck = torch.load(path, map_location=self.device)
        load_model_state(self.model, ck["model"], self.cfg.model.freeze_audio)
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.step, self.best_val = ck["epoch"], ck["step"], ck["best_val"]
        self.best_aad = ck.get("best_aad", float("-inf"))          # older checkpoints have no best_aad
        self.best_ds = ck.get("best_ds", {})                       # older checkpoints have none
        self.wandb_id = ck.get("wandb_id")
        self.log(f"resumed from {path}: next epoch {self.epoch}, step {self.step}, best_val {self.best_val:.4f}")
        return ck
