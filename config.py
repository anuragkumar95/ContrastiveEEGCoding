"""
Typed config for the contrastive stage. Loaded from YAML, overridable from the CLI
(`optim.lr=3e-4 data.batch_size=4`), and responsible for instantiating the model, datasets,
optimizer and scheduler, so the Trainer never hard-codes any of them.
"""
import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import List

import torch
import yaml


@dataclass
class DataCfg:
    map_csv: str = "sparr_trial_map.csv"
    seg_s: float = 10.0
    hop_s: float = 10.0
    delta_range: List[float] = field(default_factory=lambda: [1.0, 5.0])    # C1 time shift [min, max] s: every shifted negative is min..max away from the anchor (earlier or later); same for every dataset and split
    delta_neg_gap_s: float = 0.75            # pair_dataset: minimum gap between any two C1 time-shifted negatives (0 = delta_range[0])
    use_mixture: bool = True                 # false drops C2 and the C3 negative
    audio_rms: float = 0.05                  # every source window is power-normalised to this RMS before mixing (0 = off)
    snr_db: List[float] = field(default_factory=lambda: [-5.0, 5.0])
    require_diff_speaker: bool = True
    n_time_negs: int = 1                     # C1 negatives per anchor (different time shifts); more = harder, costs audio passes. pair_dataset: C1 shifts per anchor (5 -> groups of 6)
    n_stim_negs: int = 5                     # pair_dataset: C2 / C3 / C4 negatives per anchor (other stimuli at the same time; fewer if the subject heard fewer)
    n_triplets: int = 5                      # C4 (triplet loss): (+ve, -ve) EEG pairs per anchor (other subjects, same trial | same subject, other trial)
    eeg_norm: str = "window"                 # window = z-score each window | global = per-dataset, per-channel train-set mean/std (split_by: map)
    jitter: str = "trial"                    # train only: none | trial | window (see contrastive_dataset._start)
    subj_resample: str = "epoch"           # C3 partner subject s': epoch = fixed per (epoch, anchor), as before | visit = fresh draw at every load (train only)
    n_time_negs_range: List[int] = field(default_factory=list)   # train only: [lo, hi] -> C1 negatives drawn per sample; audio passes always run at hi (padded, masked)
    snr_resample: str = "epoch"              # epoch = SNR keyed on (A, B, t), as before | visit = fresh draw at every load (train only)
    subj_neg_independent: bool = False       # true: C3 negative subject drawn independently of s' (default reuses s' when it also heard B)
    ch_drop_p: float = 0.0                   # train only: probability a loaded EEG window gets channel dropout (pair_dataset)
    ch_drop_range: List[int] = field(default_factory=lambda: [4, 8])   # train only: [lo, hi] channels zeroed (uniform, inclusive)
    split_seed: int = 0
    val_datasets: List[str] = field(default_factory=list)     # joint map: validate (and plot) each of these datasets separately, e.g. [sparr, kul]
    dataset_weights: dict = field(default_factory=dict)       # joint map: share of each dataset in a training epoch, e.g. {sparr: 0.75, kul: 0.25}
    epoch_anchors: int = 0                   # joint map: anchors drawn per training epoch (0 = size of the train split)
    split_by: str = "stim"                   # stim = held-out trials (every subject in every split; whole `part`s where the map has one, e.g. KUL) | subject = held-out subjects | map = the map's own `split` column (joint_trial_map.csv: one val trial per subject)
    split_fracs: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])   # train/val/test, by subject
    batch_size: int = 8                      # per GPU
    num_workers: int = 4                     # per GPU


@dataclass
class ModelCfg:
    d: int = 256
    d_c: int = 16
    n_adcblocks: int = 6
    audio_backbone: str = "facebook/wav2vec2-base"   # HF id/path, or "dummy" for tests
    freeze_audio: bool = True
    audio_layer: object = "last4"             # Wav2Vec2 features: last4 (Defossez: mean of last 4 layers) | last | weighted (learned mix of all layers) | int index 0-12
    w_subj2: float = 1.0                     # weight of the other-subject term of the legacy joint forward only (C3 was removed from the pair-dataset path)
    w_c1: float = 1.0                        # sequential mode only: weights of the C1, C2 and C4 losses
    w_c2: float = 1.0
    w_c4: float = 1.0
    c3_same_dt: float = 2.0                  # C3: same stimulus within this many seconds counts as the same audio (false-negative mask)
    w_c3: float = 0.0                        # C3 = AAD loss (InfoNCE: eeg vs every attended / interferer audio of the batch, masked); 0 = off. Divisor stays 3, so w_c3=1 weighs like C1/C2/C4
    c4_margin: float = 0.3                   # C4 triplet margin on the mean frame-wise cosine: relu(cos(a,-ve) - cos(a,+ve) + margin)
    audio_power_law: float = 1.0             # sign(x)|x|^p on the audio tower input waveform (1 = off; 0.3 = strong compression)
    subject_dim: int = 64                  # width of the bottleneck the per-subject matrix acts in (d -> subject_dim -> d)
    patch_norm: str = "group"               # patch-encoder norm: "group" (GroupNorm(1,d_c), per-window per-channel; old runs) or "layer" (LayerNorm over d_c per token)
    subject_mode: str = "matrix"            # "matrix" (per-subject matrix, default / old runs) or "embedding" (per-subject vector added to the patch output)
    subject_layer: bool = True               # Defossez et al.: learnt per-subject dxd matrix on the channels after the patch encoder (spatial mixing)
    init_temp: float = 0.07
    dropout: float = 0.1                     # EEG conv-stack dropout (attention, residual and positional encoding)


@dataclass
class OptimCfg:
    lr: float = 1e-4
    audio_lr_mult: float = 0.1               # only used when the backbone is unfrozen
    wd: float = 1e-2
    warmup_steps: int = 500
    clip: float = 5.0
    amp: str = "fp16"                        # none | fp16 | bf16


@dataclass
class TrainCfg:
    epochs: int = 30
    out_dir: str = "runs/contrastive"
    seed: int = 0
    resume: bool = True                      # pick up <out_dir>/last.pt if present
    max_steps_per_epoch: int = 0             # 0 = full epoch (set small for smoke tests)
    val_max_batches: int = 0
    eeg_embed_plot: bool = True              # after every validation: EEG embeddings of 3 fixed validation signals
    pair_map_anchors: int = 16               # rows of the pair-similarity matrix: one per subject (each: 5 +ve and 4 -ve columns)
    cluster_plot: bool = True                # after every validation: 2-D scatter of pooled EEG embeddings labelled by subject / trial / stimulus
    cluster_points: int = 800                # windows in it (stratified over subjects and trials; keep <= 1000)
    subject_map: bool = True                 # after every validation: NxN cosine map of per-subject mean embeddings (split-half) + subject classification accuracy
    subject_map_n: int = 64                  # max subjects in that map
    subject_map_datasets: List[str] = field(default_factory=list)   # joint map: datasets that get the subject map, e.g. [kul] (empty = all of data.val_datasets)
    subject_map_windows: int = 100          # ~windows per subject (non-overlapping, spread over its validation recordings) averaged into the subject embeddings
    cos_sim_map: bool = True                 # after every validation: cosine-similarity map of all pair types


@dataclass
class WandbCfg:
    enabled: bool = True
    project: str = "eeg-contrastive"
    entity: str = None                       # null = your default entity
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
        cfg = cls()
        d = dict(d or {})
        dat = dict(d.get("data") or {})
        if any(k in dat for k in ("delta_min_s", "delta_max_s", "delta_max_range")):          # configs / checkpoints from before delta_range
            lo = dat.pop("delta_min_s", 1.0)
            hi = dat.pop("delta_max_s", 5.0)
            dat.pop("delta_max_range", None)
            dat.setdefault("delta_range", [lo, hi])
            d["data"] = dat
        for sec, vals in (d or {}).items():
            if not hasattr(cfg, sec):
                raise KeyError(f"unknown config section '{sec}'")
            sub = getattr(cfg, sec)
            for k, v in (vals or {}).items():
                if not hasattr(sub, k):
                    raise KeyError(f"unknown config key '{sec}.{k}'")
                setattr(sub, k, v)
        return cfg

    @classmethod
    def from_yaml(cls, path, overrides=()):
        d = yaml.safe_load(open(path)) if path else {}
        d = d or {}
        for o in overrides:                                   # "section.key=value", value parsed as YAML
            key, val = o.split("=", 1)
            sec, k = key.split(".", 1)
            d.setdefault(sec, {})[k] = yaml.safe_load(val)
        return cls.from_dict(d)

    def to_dict(self):
        return copy.deepcopy(dataclasses.asdict(self))

    # ------------------------------------------------------------ builders
    def build_pair_dataset(self, split, only=None):
        """Training / validation dataset: groups of mutually-negative windows per anchor (pair_dataset.py)."""
        from Data.pair_dataset import PairDataset
        d = self.data
        return PairDataset(
            map_csv=d.map_csv, split=split, seg_s=d.seg_s, hop_s=d.hop_s, delta_range=tuple(d.delta_range),
            delta_neg_gap_s=d.delta_neg_gap_s, n_time_negs=d.n_time_negs, n_stim_negs=d.n_stim_negs, n_triplets=d.n_triplets, use_mixture=d.use_mixture,
            snr_db=d.snr_db if isinstance(d.snr_db, dict) else tuple(d.snr_db), require_diff_speaker=d.require_diff_speaker,
            audio_rms=d.audio_rms, eeg_norm=d.eeg_norm, jitter=d.jitter if split == "train" else "none", split_by=d.split_by,
            split_fracs=tuple(d.split_fracs), split_seed=d.split_seed, seed=self.train.seed, dataset_filter=only,
            ch_drop_p=d.ch_drop_p, ch_drop_range=tuple(d.ch_drop_range))

    def build_dataset(self, split, only=None):
        """Legacy single-pair dataset (tse_train.py, eval_aad.py)."""
        """only: dataset names (joint map) whose recordings become this dataset's anchors."""
        from Data.contrastive_dataset import SparrContrastiveDataset
        d = self.data
        return SparrContrastiveDataset(
            map_csv=d.map_csv, split=split, seg_s=d.seg_s, hop_s=d.hop_s,
            delta_min_s=d.delta_range[0], delta_max_s=d.delta_range[1], use_mixture=d.use_mixture,
            snr_db=d.snr_db if isinstance(d.snr_db, dict) else tuple(d.snr_db), require_diff_speaker=d.require_diff_speaker,
            eeg_norm=d.eeg_norm, n_time_negs=d.n_time_negs, subj_resample=d.subj_resample, n_time_negs_range=d.n_time_negs_range, snr_resample=d.snr_resample, subj_neg_independent=d.subj_neg_independent, jitter=d.jitter if split == "train" else "none", split_seed=d.split_seed, split_by=d.split_by, split_fracs=tuple(d.split_fracs), seed=self.train.seed, dataset_filter=only, audio_rms=d.audio_rms)

    def build_model(self, eeg_sr=64, audio_sr=16000, n_subjects=0):
        from model.contrastive_loss import ContrastiveModule
        m = self.model
        return ContrastiveModule(w_subj2=m.w_subj2, w_c1=m.w_c1, w_c2=m.w_c2, w_c4=m.w_c4, w_c3=m.w_c3, c3_same_dt=m.c3_same_dt, c4_margin=m.c4_margin, init_temp=m.init_temp, eeg_sr=eeg_sr, audio_sr=audio_sr,
                                 d=m.d, pretrained=m.audio_backbone, freeze_audio=m.freeze_audio, audio_layer=m.audio_layer, audio_power=m.audio_power_law,
                                 d_c=m.d_c, n_adcblocks=m.n_adcblocks, n_subjects=n_subjects, subj_layer=m.subject_layer, subj_dim=m.subject_dim, subj_mode=m.subject_mode, patch_norm=m.patch_norm, dropout=m.dropout)

    def build_optimizer(self, model):
        o = self.optim
        w2v = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(W2V_PREFIX)]
        rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(W2V_PREFIX)]
        groups = [{"params": rest, "lr": o.lr}]
        if w2v:
            groups.append({"params": w2v, "lr": o.lr * o.audio_lr_mult})
        return torch.optim.AdamW(groups, weight_decay=o.wd)

    def build_scheduler(self, opt, total_steps):
        """Linear warmup then cosine decay to 0, stepped once per optimizer step."""
        w = self.optim.warmup_steps

        def f(step):
            if step < w:
                return (step + 1) / w
            return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total_steps - w)))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
