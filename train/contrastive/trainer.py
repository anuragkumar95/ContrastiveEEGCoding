"""
Trainer for the EEG <-> audio contrastive stage (single process or DistributedDataParallel).

    trainer = Trainer(cfg)    # builds datasets, model, optimizer and scheduler from the config
    trainer.train()           # per epoch: train_one_epoch -> validation -> test -> checkpoints

forward_step() is the only place a batch goes through the model (training and evaluation).
Checkpoints in <train.out_dir>: best.pt (highest validation aad_acc), best_loss.pt (lowest validation infonce_loss), epoch_NNN.pt (every epoch, saved after its validation) and last.pt (resume point).

Metrics (identical keys for train / val / test):
  infonce_loss      weighted mean of the time_shift, attn_swap and sub_inv losses
  infonce_loss_time_shift/attn_swap/sub_inv   loss of each pair type (time shift, attention swap / other stimuli, subject triplet hinge)
  acc_time_shift / acc_attn_swap   the positive beats every negative of the group
  acc_sub_inv            share of triplets with cos(anchor, +ve) > cos(anchor, -ve), chance 0.5
  acc_swap          KUL swap pairs; val / test: whole held-out recordings, train: attn_swap batch anchors
  aad_acc           cos(eeg, attended) > cos(eeg, interferer); never in the loss, but the model-selection metric (best.pt = highest val aad_acc)
  acc_c3, infonce_loss_c3   only when model.w_c3 > 0 (AAD loss)
  acc_dir, loss_dir         only when model.add_direction_classification
  lr                train only
wandb (rank 0): train/* is logged every step (x = step); val/<dataset>/* and test/<dataset>/* every epoch (x = epoch).
"""
import contextlib
import csv
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from config import Config, W2V_PREFIX
from Data.contrastive_dataset import BalancedSampler
from diagnostics import Diagnostics


@dataclass
class EvalSet:
    """One validation / test dataset and its fixed diagnostic inputs (built on rank 0 only)."""
    name: str            # dataset name in a joint map, "" otherwise
    kind: str            # "val" or "test"
    ds: Any
    loader: Any = None
    probe: Any = None
    pair_set: Any = None
    subj_set: Any = None
    cluster_set: Any = None


def load_model_state(model, state, freeze_audio=True):
    """Load checkpoint weights into a model; only the frozen audio backbone (not stored) and the optional direction head may be absent.
    ARGS
       model        : model to load into, nn.Module
       state        : checkpoint state dict, dict
       freeze_audio : whether the audio backbone is frozen (and so missing from the checkpoint), bool
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = W2V_PREFIX if freeze_audio else "\0"
    bad = [k for k in missing if not k.startswith(allowed) and not k.startswith("dir_head.")]
    unexpected = [k for k in unexpected if not k.startswith("dir_head.")]
    assert not unexpected and not bad, f"checkpoint mismatch: missing={bad} unexpected={unexpected}"


class Trainer(Diagnostics):
    def __init__(self, cfg: Config):
        """Build everything from the config and resume from <out_dir>/last.pt when asked.
        ARGS
           cfg : full contrastive config, Config
        """
        self.cfg = cfg
        # ---- fixed defaults (not in the config)
        self.ckpt_metric = "aad_acc"                                     # validation metric that selects best.pt (higher is better)
        self.mean_keys = ("infonce_loss", "aad_acc", "infonce_loss_c3", "acc_c3")   # averaged over datasets in a joint map
        self.task_order = ("sub_inv", "c3", "attn_swap", "time_shift")                       # backward order; time_shift last: its graph touches every parameter (DDP)
        self.running_keys = ("infonce_loss", "aad_acc", "infonce_loss_c3", "acc_c3", "acc_dir")   # shown in the progress bar
        self.swap_batch = 8                                              # windows per forward pass of the recording-level swap accuracy
        self.probe_n = 2                                                 # fixed signals in the embedding plot
        self.seeds = dict(pair=1, subject=2, cluster=3)                  # fixed diagnostic sets: same windows every epoch
        self.best_path = os.path.join(cfg.train.out_dir, "best.pt")
        self.loss_metric = "infonce_loss"                                # validation metric that selects best_loss.pt (lower is better; mean over datasets in a joint map)
        self.best_loss_path = os.path.join(cfg.train.out_dir, "best_loss.pt")
        self.last_path = os.path.join(cfg.train.out_dir, "last.pt")
        self.epoch, self.step, self.best_val = 0, 0, float("-inf")       # epoch = next epoch to run; best_val = best ckpt_metric so far
        self.best_loss = float("inf")                                    # best (lowest) loss_metric so far
        self.wandb_id, self._shift_hist = None, {}

        self._setup_distributed()
        torch.manual_seed(cfg.train.seed + self.rank)
        os.makedirs(cfg.train.out_dir, exist_ok=True)

        self.train_ds = cfg.build_pair_dataset("train")
        names = cfg.data.val_datasets or [None]                          # joint map: one val / test set per dataset
        self.vsets = [EvalSet(n or "", "val", cfg.build_pair_dataset("val", only=[n] if n else None)) for n in names]
        self.tsets = [EvalSet(n or "", "test", cfg.build_pair_dataset("test", only=[n] if n else None)) for n in names] \
            if self._map_has_split("test") else []
        self._build_loaders()

        self.model = cfg.build_model(
            self.train_ds.eeg_sr, 
            self.train_ds.audio_sr, 
            self.train_ds.n_subjects
        ).to(self.device)

        self.dmodel = (
            DDP(
                self.model, 
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                broadcast_buffers=False
            ) if self.ddp else self.model
        )
        
        self.train_tasks = tuple(t for t in self.task_order if t in self.model.tasks)
        self.opt = cfg.build_optimizer(self.model)
        self.steps_per_epoch = min(cfg.train.max_steps_per_epoch or len(self.train_loader), len(self.train_loader))
        self.sched = cfg.build_scheduler(self.opt, cfg.train.epochs * self.steps_per_epoch)
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.optim.amp)
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and cfg.optim.amp == "fp16")

        if cfg.train.resume and os.path.exists(self.last_path):
            self.load_checkpoint(self.last_path)
        self.logf = open(os.path.join(cfg.train.out_dir, "log.jsonl"), "a") if self.main else None
        if self.main:
            json.dump(cfg.to_dict(), open(os.path.join(cfg.train.out_dir, "config.json"), "w"), indent=1)
        self._init_wandb()
        if self.main:
            self._build_diagnostic_sets()
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.log(f"world={self.world} device={self.device} train_anchors={len(self.train_ds)} "
                 f"val_anchors={ {v.name or 'val': len(v.ds) for v in self.vsets} } "
                 f"test_anchors={ {v.name or 'test': len(v.ds) for v in self.tsets} } trainable_params={n_tr / 1e6:.2f}M "
                 f"steps/epoch={self.steps_per_epoch}")

    # ============================================================ setup
    def _setup_distributed(self):
        """Detect torchrun, init the process group, and set rank / world / device."""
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

    def _map_has_split(self, name):
        """Check whether the trial map has rows of a split.
        ARGS
           name : split name (train / val / test), str
        Returns
           True if split_by is 'map' and at least one row has that split, bool
        """
        d = self.cfg.data
        return d.split_by == "map" and any(r["split"] == name for r in csv.DictReader(open(d.map_csv)))

    def _build_loaders(self):
        """Create the train sampler and the train / val / test DataLoaders."""
        d, seed = self.cfg.data, self.cfg.train.seed
        if d.dataset_weights:                                            # joint training: fixed share of each dataset per epoch
            ds_of = np.array([self.train_ds.m.dataset[r] for r, _ in self.train_ds.anchors])
            names = list(d.dataset_weights)
            groups = [np.flatnonzero(ds_of == n) for n in names]
            assert all(len(g) for g in groups), f"no train anchors for one of {names}"
            self.train_sampler = BalancedSampler(groups, [d.dataset_weights[n] for n in names], d.epoch_anchors or len(self.train_ds),
                                                 self.rank, self.world, seed, d.batch_size)
        elif self.ddp:
            self.train_sampler = DistributedSampler(self.train_ds, self.world, self.rank, shuffle=True, drop_last=True, seed=seed)
        else:
            self.train_sampler = None

        def make(ds, sampler, train):
            return DataLoader(ds, d.batch_size, sampler=sampler, shuffle=train and sampler is None, num_workers=d.num_workers,
                              pin_memory=self.device.type == "cuda", collate_fn=ds.collate, drop_last=train,
                              persistent_workers=d.num_workers > 0)
        self.train_loader = make(self.train_ds, self.train_sampler, True)
        for es in self.vsets + self.tsets:
            es.loader = make(es.ds, DistributedSampler(es.ds, self.world, self.rank, shuffle=False) if self.ddp else None, False)

    def _build_diagnostic_sets(self):
        """Pick the fixed windows of every enabled validation plot (rank 0 only)."""
        t = self.cfg.train
        for es in self.vsets:
            es.probe = (self._select_probe_items(es.ds) or None) if t.eeg_embed_plot else None
            es.pair_set = (self._build_pair_set(t.pair_map_anchors, es.ds) or None) if t.cos_sim_map else None
            use_subj = t.subject_map and (not t.subject_map_datasets or es.name in t.subject_map_datasets)
            es.subj_set = self._build_subject_set(t.subject_map_n, t.subject_map_windows, es.ds) if use_subj else None
            es.cluster_set = self._build_cluster_set(t.cluster_points, es.ds) if t.cluster_plot else None

    # ============================================================ small helpers
    def log(self, *a):
        """Print on rank 0 only."""
        if self.main:
            print(*a, flush=True)

    def prefix(self, es):
        """Return the wandb namespace of an evaluation set.
        ARGS
           es : evaluation set, EvalSet
        Returns
           'val' / 'test', or 'val/<dataset>' / 'test/<dataset>' for a joint map, str
        """
        return f"{es.kind}/{es.name}" if es.name else es.kind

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

    def _to_device(self, x):
        """Move every tensor of a (nested) batch to the device.
        ARGS
           x : tensor, dict of them, or any other object (returned unchanged)
        Returns
           The same structure on the device
        """
        if torch.is_tensor(x):
            return x.to(self.device, non_blocking=True)
        return {k: self._to_device(v) for k, v in x.items()} if isinstance(x, dict) else x

    @staticmethod
    def _accumulate(acc, stats):
        """Add {name: (sum, count)} stats into a running {name: [sum, count]} dict."""
        for k, (s, n) in stats.items():
            a = acc.setdefault(k, [0.0, 0.0])
            a[0] += float(s)
            a[1] += float(n)

    def _reduce(self, acc):
        """Average accumulated stats over all ranks with one collective.
        ARGS
           acc : {name: [sum, count]}
        Returns
           {name: mean}, keys with a zero count are dropped, dict
        """
        keys = list(acc)
        t = torch.tensor([acc[k] for k in keys], device=self.device, dtype=torch.float64)
        if self.ddp:
            dist.all_reduce(t)
        return {k: (t[i, 0] / t[i, 1]).item() for i, k in enumerate(keys) if t[i, 1] > 0}

    def _bar(self, **kw):
        """Create a progress bar on rank 0 (refreshes rarely when stderr is not a terminal)."""
        return tqdm(disable=not self.main, dynamic_ncols=True, mininterval=0.5 if sys.stderr.isatty() else 60,
                    leave=kw.pop("leave", True),
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]", **kw)

    # ============================================================ forward / train / evaluate
    def forward_step(self, batch, task="all", return_sims=False):
        """Run the model on one batch (the single entry point for training and evaluation).
        ARGS
           batch       : collated pair_dataset batch, dict of tensors
           task        : 'time_shift' | 'attn_swap' | 'c3' | 'sub_inv' for one pair type, 'all' for every pair type, str
           return_sims : also return the per-anchor cosine similarities of every pair type, bool
        Returns
           (loss, stats {name: (sum, count)}, sims {name: tensor (B,)} or {}); loss is the scalar to backpropagate
        """
        batch = self._to_device(batch)
        with self._autocast():
            out = self.dmodel(batch, task=task, return_sims=return_sims)
        return out[0], out[1], (out[2] if return_sims else {})

    def _train_step(self, batch):
        """Backpropagate every pair type on one batch (grads accumulate), then take one optimizer step.
        ARGS
           batch : collated pair_dataset batch, dict of tensors
        Returns
           Running stats {name: [sum, count]} of the batch, dict
        """
        self.opt.zero_grad(set_to_none=True)
        stats = {}
        for i, task in enumerate(self.train_tasks):
            last = i == len(self.train_tasks) - 1
            with contextlib.nullcontext() if (last or not self.ddp) else self.dmodel.no_sync():   # all-reduce only on the last backward
                loss, st, _ = self.forward_step(batch, task)
                self.scaler.scale(loss).backward()
            self._accumulate(stats, st)
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.clip)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self.step += 1
        return stats

    def train_one_epoch(self, epoch):
        """Train for one epoch and log train/* to wandb after every step.
        ARGS
           epoch : 0-based epoch index, int
        Returns
           Epoch means of the running metrics (infonce_loss, aad_acc, ...), dict
        """
        self.train_ds.set_epoch(epoch)
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()
        run, cnt = {}, {}
        bar = self._bar(total=self.steps_per_epoch, desc=f"epoch {epoch + 1}/{self.cfg.train.epochs} train")
        for i, batch in enumerate(self.train_loader):
            if i >= self.steps_per_epoch:
                break
            lr = self.opt.param_groups[0]["lr"]                          # lr used for this step
            m = self._reduce(self._train_step(batch)) | {"lr": lr}                           # collective: every rank calls it
            self.log_wandb("train", m)
            for k in self.running_keys:
                if k in m:
                    cnt[k] = cnt.get(k, 0) + 1
                    run[k] = run.get(k, 0.0) + (m[k] - run.get(k, 0.0)) / cnt[k]
            bar.set_postfix({**{k: f"{v:.3f}" for k, v in run.items()}, "lr": f"{lr:.1e}"}, refresh=False)
            bar.update(1)
        bar.close()
        return run

    @torch.no_grad()
    def _evaluate_set(self, es, epoch):
        """Evaluate one validation / test set; validation sets also produce their plots.
        ARGS
           es    : evaluation set, EvalSet
           epoch : 0-based epoch index, int
        Returns
           Mean metrics over the whole set, dict
        """
        want_sims = es.kind == "val" and self.cfg.train.cos_sim_map
        acc, sims, keys = {}, [], []
        n = min(len(es.loader), self.cfg.train.val_max_batches or len(es.loader))
        bar = self._bar(total=n, desc=f"{es.kind} {es.name}".strip(), leave=False)
        with self._eval_mode():
            for i, batch in enumerate(es.loader):
                if i >= n:
                    break
                bar.update(1)
                _, stats, sm = self.forward_step(batch, "all", return_sims=want_sims)
                if want_sims:
                    sims.append({k: v.float().cpu().numpy() for k, v in sm.items()})
                    keys.append(np.stack([batch["row"].numpy(), batch["t_start"].numpy()], 1))
                self._accumulate(acc, stats)
        bar.close()
        m = self._reduce(acc)
        if self.main:
            swap = self._swap_acc(es)
            if swap is not None:
                m["acc_swap"] = swap                                     # whole-recording value replaces the attn_swap-batch one
        shift = {k: m.pop(k) for k in [k for k in m if k.startswith("time_shift_bin/")]}     # per-shift time_shift accuracy: plot only
        self.log_wandb(self.prefix(es), m, epoch + 1)
        if es.kind == "val":
            self.run_diagnostics(es, epoch, shift, sims, keys)
        return m

    def _evaluate(self, sets, epoch):
        """Evaluate every set of a split and merge the results.
        ARGS
           sets  : evaluation sets of one split, list of EvalSet
           epoch : 0-based epoch index, int
        Returns
           Metrics of the single set, or {<dataset>/<metric>} plus dataset means of the selection metrics for a joint map, dict
        """
        per = {es.name: self._evaluate_set(es, epoch) for es in sets}
        if len(per) == 1:
            return next(iter(per.values()))
        out = {f"{n}/{k}": v for n, m in per.items() for k, v in m.items()}
        for k in self.mean_keys:                                         # a key is absent from sets that have no such windows (e.g. no interferer -> no aad_acc)
            vals = [m[k] for m in per.values() if k in m]
            if vals:
                out[k] = float(np.mean(vals))
        self.log_wandb(sets[0].kind, {k: v for k, v in out.items() if k in self.mean_keys}, epoch + 1)
        return out

    def validation(self, epoch):
        """Validate on every validation set, with plots (val/*).
        ARGS
           epoch : 0-based epoch index, int
        Returns
           Validation metrics, dict; ['aad_acc'] is the checkpoint-selection value
        """
        out = self._evaluate(self.vsets, epoch)
        if self.main:
            self._subject_matrix_map(epoch)
        return out

    def test(self, epoch):
        """Evaluate on every test set, without plots (test/*).
        ARGS
           epoch : 0-based epoch index, int
        Returns
           Test metrics, dict; empty when the map has no test rows
        """
        return self._evaluate(self.tsets, epoch) if self.tsets else {}

    def train(self):
        """Train for cfg.train.epochs (resuming from the loaded epoch): train, validate, test, then checkpoint after each epoch."""
        for epoch in range(self.epoch, self.cfg.train.epochs):
            t0 = time.time()
            train = self.train_one_epoch(epoch)
            val = self.validation(epoch)
            test = self.test(epoch)
            self.epoch = epoch + 1
            if val[self.ckpt_metric] > self.best_val:
                self.best_val = val[self.ckpt_metric]
                self.save_checkpoint(self.best_path)
            if val[self.loss_metric] < self.best_loss:
                self.best_loss = val[self.loss_metric]
                self.save_checkpoint(self.best_loss_path)
            self.save_checkpoint(os.path.join(self.cfg.train.out_dir, f"epoch_{self.epoch:03d}.pt"))
            self.save_checkpoint(self.last_path)
            self._log_epoch(epoch, train, val, test, time.time() - t0)
        if self.wandb is not None:
            self.wandb.finish()
        if self.main:
            self.logf.close()
        if self.ddp:
            dist.destroy_process_group()

    def _log_epoch(self, epoch, train, val, test, sec):
        """Print the epoch summary and append it to log.jsonl (rank 0).
        ARGS
           epoch : 0-based epoch index, int
           train / val / test : metric dicts of the epoch
           sec   : epoch duration in seconds, float
        """
        if not self.main:
            return
        fmt = lambda m: " ".join(f"{k} {v:.4f}" for k, v in m.items())
        tqdm.write(f"epoch {epoch + 1}/{self.cfg.train.epochs} | val {fmt(val)}" + (f" | test {fmt(test)}" if test else "")
                   + f" | best {self.ckpt_metric} {self.best_val:.4f} | best {self.loss_metric} {self.best_loss:.4f} | {sec / 60:.1f} min", file=sys.stdout)
        self.logf.write(json.dumps(dict(epoch=epoch, step=self.step, train=train, val=val, test=test, best_val=self.best_val, best_loss=self.best_loss, sec=sec)) + "\n")
        self.logf.flush()

    # ============================================================ checkpoints
    def save_checkpoint(self, path):
        """Save model (without the frozen backbone), optimizer, scheduler, grad scaler, counters, wandb id and config (rank 0, atomic).
        ARGS
           path : checkpoint file, str
        """
        if not self.main:
            return
        skip = W2V_PREFIX if self.cfg.model.freeze_audio else "\0"
        ck = dict(model={k: v for k, v in self.model.state_dict().items() if not k.startswith(skip)},
                  opt=self.opt.state_dict(), sched=self.sched.state_dict(), scaler=self.scaler.state_dict(),
                  epoch=self.epoch, step=self.step, best_val=self.best_val, best_loss=self.best_loss, wandb_id=self.wandb_id, config=self.cfg.to_dict())
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)                                  # a crash never leaves a half-written file

    def load_checkpoint(self, path):
        """Restore model, optimizer, scheduler, scaler and counters to continue training where the checkpoint left off.
        ARGS
           path : checkpoint file, str
        Returns
           The raw checkpoint, dict
        """
        ck = torch.load(path, map_location=self.device)
        load_model_state(self.model, ck["model"], self.cfg.model.freeze_audio)
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.step, self.best_val = ck["epoch"], ck["step"], ck["best_val"]
        self.best_loss = ck.get("best_loss", float("inf"))                # checkpoints from before best_loss.pt: restart its tracking
        self.wandb_id = ck.get("wandb_id")
        self.log(f"resumed from {path}: next epoch {self.epoch}, step {self.step}, best_val {self.best_val:.4f}")
        return ck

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
            self.wandb = wandb.init(project=w.project, entity=w.entity, name=w.name, tags=w.tags, id=self.wandb_id,
                                    resume="allow", config=self.cfg.to_dict(), dir=self.cfg.train.out_dir)
            wandb.define_metric("train/*", step_metric="step")           # train curves: x = optimizer step
            wandb.define_metric("epoch")
            wandb.define_metric("val/*", step_metric="epoch")            # val / test curves: x = epochs completed
            wandb.define_metric("test/*", step_metric="epoch")
        except Exception as e:
            print(f"!!! wandb init failed, continuing WITHOUT wandb logging: {e!r}", flush=True)
            self.wandb = None

    def log_wandb(self, prefix, metrics, epoch=None):
        """Log scalar metrics as <prefix>/<name>, on the step axis (train) or the epoch axis (val / test).
        ARGS
           prefix  : namespace, e.g. 'train', 'val', 'val/kul', str
           metrics : {name: value}, dict
           epoch   : epochs completed; None for per-step train logs, int or None
        """
        if self.wandb is not None and metrics:
            self.wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()} | ({"step": self.step} if epoch is None else {"epoch": epoch}))

    def log_image(self, prefix, key, path, epoch):
        """Log a saved image as <prefix>/<key> on the epoch axis.
        ARGS
           prefix : namespace, str
           key    : image name, str
           path   : PNG file, str
           epoch  : epochs completed, int
        """
        if self.wandb is not None:
            import wandb
            self.wandb.log({f"{prefix}/{key}": wandb.Image(path), "epoch": epoch})
