"""
Typed config of the contrastive stage: loaded from YAML, overridable from the CLI (`optim.lr=3e-4 data.batch_size=4`),
and the factory of the datasets, model, optimizer and scheduler. Only settings that change between runs live here.
"""
import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, List

import torch
import yaml


@dataclass
class DataCfg:
    map_csv: str = "sparr_trial_map.csv"
    seg_s: float = 10.0                      # window length (s)
    hop_s: Any = 10.0                        # window hop (s); number or {dataset: number}
    delta_range: List[float] = field(default_factory=lambda: [1.0, 5.0])   # time_shift offset range [min, max] (s), earlier or later
    delta_neg_gap_s: float = 0.75            # min gap between two time_shift negatives (0 = delta_range[0])
    use_mixture: bool = True                 # false drops attn_swap and the interferer
    audio_rms: float = 0.05                  # RMS every source window is normalised to before mixing (0 = off)
    snr_db: List[float] = field(default_factory=lambda: [-5.0, 5.0])    # mixture SNR range (dB)
    require_diff_speaker: bool = True        # interferer must be another speaker
    n_time_negs: int = 1                     # time_shift negatives per anchor (same trial, other times)
    n_stim_negs: int = 5                     # attn_swap / sub_inv other-stimulus negatives per anchor
    swap_pairs: bool = False                 # KUL: attn_swap = swapped attention of the partner trial instead of other stimuli
    n_triplets: int = 5                      # sub_inv (+ve, -ve) EEG pairs per anchor
    eeg_norm: str = "window"                 # window = z-score per window | global = per-dataset train mean / std (split_by: map)
    jitter: str = "trial"                    # train only: none | trial | window start jitter
    subj_resample: str = "epoch"             # legacy dataset only
    n_time_negs_range: List[int] = field(default_factory=list)   # legacy dataset only
    snr_resample: str = "epoch"              # legacy dataset only
    subj_neg_independent: bool = False       # legacy dataset only
    ch_drop_p: float = 0.0                   # train only: probability a window gets channel dropout
    swap_p: float = 0.0                      # train only: probability an anchor's EEG is hemisphere-mirrored
    ch_drop_range: List[int] = field(default_factory=lambda: [4, 8])   # train only: [lo, hi] channels zeroed
    split_seed: int = 0
    val_datasets: List[str] = field(default_factory=list)     # joint map: datasets validated (and plotted) separately
    dataset_weights: dict = field(default_factory=dict)       # joint map: share of each dataset per training epoch
    epoch_anchors: int = 0                   # joint map: anchors per training epoch (0 = train split size)
    split_by: str = "stim"                   # stim = held-out trials | subject = held-out subjects | map = the map's `split` column
    isolate_splits: Any = True               # split_by map: val / test lookups use rows of their own split only (bool or {dataset: bool})
    split_fracs: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])   # train / val / test, for split_by stim / subject
    batch_size: int = 8                      # per GPU
    num_workers: int = 4                     # per GPU


@dataclass
class ModelCfg:
    d: int = 256                             # embedding width of both towers
    d_c: int = 16                            # patch-encoder channel width
    n_adcblocks: int = 6                     # EEG conv blocks
    audio_backbone: str = "facebook/wav2vec2-base"   # HF id / path, or "dummy" for tests
    freeze_audio: bool = True
    audio_layer: object = "last4"            # last | last4 | weighted | mean:a-b | int index of the wav2vec2 hidden state(s) used
    w_subj2: float = 1.0                     # legacy joint forward only
    w_time_shift: float = 1.0                        # loss weights of the pair types
    w_attn_swap: float = 1.0
    w_sub_inv: float = 1.0
    c3_same_dt: float = 2.0                  # C3: same stimulus within this many seconds counts as the same audio
    w_c3: float = 0.0                        # C3 = AAD loss over the batch (0 = off)
    sub_inv_margin: float = 0.3                   # sub_inv triplet margin on the mean frame-wise cosine
    audio_power_law: float = 1.0             # sign(x)|x|^p on the audio waveform (1 = off)
    subject_dim: int = 64                    # bottleneck width of the per-subject layer
    patch_norm: str = "group"                # patch-encoder norm: group | layer
    subject_mode: str = "matrix"             # matrix = per-subject matrix | embedding = per-subject vector
    subject_layer: bool = True               # per-subject layer on the EEG channels (Defossez et al.)
    add_direction_classification: bool = False   # auxiliary attended-side (L / R) classifier on the EEG embeddings
    w_direction: float = 0.2                 # weight of that classifier's loss
    init_temp: float = 0.07                  # initial softmax temperature
    dropout: float = 0.1                     # EEG conv-stack dropout


@dataclass
class OptimCfg:
    lr: float = 1e-4
    audio_lr_mult: float = 0.1               # lr multiplier of an unfrozen audio backbone
    wd: float = 1e-2
    warmup_steps: int = 500
    clip: float = 5.0                        # gradient-norm clip
    amp: str = "fp16"                        # none | fp16 | bf16


@dataclass
class TrainCfg:
    epochs: int = 30
    out_dir: str = "runs/contrastive"
    seed: int = 0
    resume: bool = True                      # continue from <out_dir>/last.pt if present
    max_steps_per_epoch: int = 0             # 0 = full epoch (small for smoke tests)
    val_max_batches: int = 0                 # 0 = whole validation / test set
    eeg_embed_plot: bool = True              # EEG embeddings of fixed validation signals
    pair_map_anchors: int = 16               # rows of the pair-similarity matrix (one per subject)
    cluster_plot: bool = True                # t-SNE of pooled EEG embeddings
    cluster_points: int = 800                # windows in it
    subject_map: bool = True                 # split-half subject similarity map and subject classification
    subject_map_n: int = 64                  # max subjects in it
    subject_map_datasets: List[str] = field(default_factory=list)   # joint map: datasets that get it (empty = all)
    subject_map_windows: int = 100           # about this many windows per subject
    cos_sim_map: bool = True                 # cosine-similarity maps of all pair types


@dataclass
class WandbCfg:
    enabled: bool = True
    project: str = "eeg-contrastive"
    entity: str = None                       # null = default entity
    name: str = None                         # null = wandb picks a name
    tags: List[str] = field(default_factory=list)


W2V_PREFIX = "enc.audio_tower.w2v."


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)

    # ------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d):
        """Build a Config from a nested dict; unknown sections or keys raise, legacy delta keys are converted.
        ARGS
           d : {section: {key: value}}, dict or None
        Returns
           The config, Config
        """
        cfg = cls()
        d = dict(d or {})
        dat = dict(d.get("data") or {})
        if any(k in dat for k in ("delta_min_s", "delta_max_s", "delta_max_range")):          # configs / checkpoints from before delta_range
            lo = dat.pop("delta_min_s", 1.0)
            hi = dat.pop("delta_max_s", 5.0)
            dat.pop("delta_max_range", None)
            dat.setdefault("delta_range", [lo, hi])
            d["data"] = dat
        mod = dict(d.get("model") or {})                      # configs / checkpoints from before the pair-type rename
        for old, new in (("w_c1", "w_time_shift"), ("w_c2", "w_attn_swap"), ("w_c4", "w_sub_inv"), ("c4_margin", "sub_inv_margin")):
            if old in mod:
                mod.setdefault(new, mod.pop(old))
                d["model"] = mod
        for sec, vals in (d or {}).items():
            if not hasattr(cfg, sec):
                raise KeyError(f"unknown config section '{sec}'")
            sub = getattr(cfg, sec)
            for k, v in (vals or {}).items():
                if (sec, k) == ("train", "swap_acc_subjects"):          # removed option (acc_swap now uses every fully held-out swap pair)
                    continue
                if not hasattr(sub, k):
                    raise KeyError(f"unknown config key '{sec}.{k}'")
                setattr(sub, k, v)
        return cfg

    @classmethod
    def from_yaml(cls, path, overrides=()):
        """Load a YAML file and apply CLI overrides.
        ARGS
           path      : YAML file, str or None
           overrides : 'section.key=value' strings, value parsed as YAML, list of str
        Returns
           The config, Config
        """
        d = yaml.safe_load(open(path)) if path else {}
        d = d or {}
        for o in overrides:                                   # "section.key=value", value parsed as YAML
            key, val = o.split("=", 1)
            sec, k = key.split(".", 1)
            d.setdefault(sec, {})[k] = yaml.safe_load(val)
        return cls.from_dict(d)

    def to_dict(self):
        """Return the config as a plain nested dict (deep copy)."""
        return copy.deepcopy(dataclasses.asdict(self))

    # ------------------------------------------------------------ builders
    def build_pair_dataset(self, split, only=None):
        """Build the contrastive dataset of a split (groups of mutually-negative windows per anchor).
        ARGS
           split : train | val | test, str
           only  : dataset names of a joint map kept as anchors, list of str or None
        Returns
           The dataset, PairDataset
        """
        from Data.pair_dataset import PairDataset
        d = self.data
        return PairDataset(
            map_csv=d.map_csv, split=split, seg_s=d.seg_s, hop_s=d.hop_s, delta_range=tuple(d.delta_range),
            delta_neg_gap_s=d.delta_neg_gap_s, n_time_negs=d.n_time_negs, n_stim_negs=d.n_stim_negs, n_triplets=d.n_triplets, use_mixture=d.use_mixture,
            snr_db=d.snr_db if isinstance(d.snr_db, dict) else tuple(d.snr_db), require_diff_speaker=d.require_diff_speaker,
            audio_rms=d.audio_rms, eeg_norm=d.eeg_norm, jitter=d.jitter if split == "train" else "none", split_by=d.split_by,
            split_fracs=tuple(d.split_fracs), split_seed=d.split_seed, seed=self.train.seed, dataset_filter=only,
            ch_drop_p=d.ch_drop_p, ch_drop_range=tuple(d.ch_drop_range), swap_pairs=d.swap_pairs, swap_p=d.swap_p, isolate_splits=d.isolate_splits)

    def build_dataset(self, split, only=None):
        """Build the legacy single-pair dataset (tse_train.py, eval_aad.py).
        ARGS
           split : train | val | test, str
           only  : dataset names of a joint map kept as anchors, list of str or None
        Returns
           The dataset, SparrContrastiveDataset
        """
        from Data.contrastive_dataset import SparrContrastiveDataset
        d = self.data
        return SparrContrastiveDataset(
            map_csv=d.map_csv, split=split, seg_s=d.seg_s, hop_s=d.hop_s,
            delta_min_s=d.delta_range[0], delta_max_s=d.delta_range[1], use_mixture=d.use_mixture,
            snr_db=d.snr_db if isinstance(d.snr_db, dict) else tuple(d.snr_db), require_diff_speaker=d.require_diff_speaker,
            eeg_norm=d.eeg_norm, n_time_negs=d.n_time_negs, subj_resample=d.subj_resample, n_time_negs_range=d.n_time_negs_range, snr_resample=d.snr_resample, subj_neg_independent=d.subj_neg_independent, jitter=d.jitter if split == "train" else "none", split_seed=d.split_seed, split_by=d.split_by, split_fracs=tuple(d.split_fracs), seed=self.train.seed, dataset_filter=only, audio_rms=d.audio_rms)

    def build_model(self, eeg_sr=64, audio_sr=16000, n_subjects=0):
        """Build the two-tower contrastive model.
        ARGS
           eeg_sr     : EEG sampling rate (Hz), int
           audio_sr   : audio sampling rate (Hz), int
           n_subjects : number of subjects (size of the per-subject layer), int
        Returns
           The model, ContrastiveModule
        """
        from model.TRACE.contrastive_loss import ContrastiveModule
        m = self.model
        return ContrastiveModule(w_subj2=m.w_subj2, w_time_shift=m.w_time_shift, w_attn_swap=m.w_attn_swap, w_sub_inv=m.w_sub_inv, w_c3=m.w_c3, c3_same_dt=m.c3_same_dt, sub_inv_margin=m.sub_inv_margin, init_temp=m.init_temp, add_direction=m.add_direction_classification, w_direction=m.w_direction, eeg_sr=eeg_sr, audio_sr=audio_sr,
                                 d=m.d, pretrained=m.audio_backbone, freeze_audio=m.freeze_audio, audio_layer=m.audio_layer, audio_power=m.audio_power_law,
                                 d_c=m.d_c, n_adcblocks=m.n_adcblocks, n_subjects=n_subjects, subj_layer=m.subject_layer, subj_dim=m.subject_dim, subj_mode=m.subject_mode, patch_norm=m.patch_norm, dropout=m.dropout)

    def build_optimizer(self, model):
        """Build AdamW (a separate lr group for an unfrozen audio backbone).
        ARGS
           model : model whose trainable parameters are optimised, nn.Module
        Returns
           The optimizer, torch.optim.AdamW
        """
        o = self.optim
        w2v = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(W2V_PREFIX)]
        rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(W2V_PREFIX)]
        groups = [{"params": rest, "lr": o.lr}]
        if w2v:
            groups.append({"params": w2v, "lr": o.lr * o.audio_lr_mult})
        return torch.optim.AdamW(groups, weight_decay=o.wd)

    def build_scheduler(self, opt, total_steps):
        """Build a linear-warmup then cosine-decay-to-0 schedule, stepped once per optimizer step.
        ARGS
           opt         : optimizer, torch.optim.Optimizer
           total_steps : optimizer steps of the whole run, int
        Returns
           The scheduler, LambdaLR
        """
        w = self.optim.warmup_steps

        def f(step):
            if step < w:
                return (step + 1) / w
            return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total_steps - w)))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
