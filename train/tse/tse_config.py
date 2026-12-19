"""
Typed config for the TSE stage (train_tse.py). Loaded from YAML, overridable from the CLI (`optim.lr=3e-4 train.epochs=20`).

Windows come from Data/tse_dataset.TSEDataset, built on the trial map `data.map_csv` (its `split` column defines train / val / test). The
window length, SNR, RMS and EEG normalisation come from the contrastive checkpoint `enc_ckpt`, so the TSE sees the windows the frozen EEG
tower was trained on; `data.overrides` can change any of those keys.
"""
import copy
import dataclasses
import os
from dataclasses import dataclass, field
from typing import List

import yaml

from config import Config


@dataclass
class TSEDataCfg:
    val_ds: object = None                        # datasets the VALIDATION set covers (same values as ds); null = same as ds. The best checkpoint follows val/sisdr_mean over these
    test_ds: object = None                       # datasets the TEST set covers; null = same as ds
    ds: object = "all"                          # datasets used: 'all' (every dataset of the map: sparr + kul) | 'sparr' | 'kul' | a list. Val / test are always reported per dataset
    map_csv: str = "Data/joint_trial_map_final.csv"   # the trial map with the train / val / test `split` column (same file as the contrastive stage)
    seg_s: float = 5.0                           # window length (s). The EEG tower sees 5 s (what it was trained on): longer windows are cut into non-overlapping 5 s chunks, encoded separately and concatenated along time
    overlap_s: object = None                     # overlap (s) between consecutive windows of a recording = seg_s - hop: 0 = non-overlapping, 2.5 = 50 %. null = use hop_s. Set only one of overlap_s / hop_s
    eval_hop_s: object = None                    # window hop (s) of the val / test sets only (number or {dataset: s}); null = same as hop_s. Use seg_s for non-overlapping windows: a dense hop makes every evaluation cover ~10x more windows
    hop_s: object = None                         # window hop (s): number or {dataset: s}; null = the encoder config's hop_s (null -> seg_s if absent)
    swap_p: float = 0.25                         # train only: chance an item's EEG (attended and swap) is hemisphere-mirrored (left <-> right electrodes), BEFORE channel dropout
    ch_drop_p: float = 0.1                       # train only: chance each EEG window gets channel dropout, applied after the mirror
    ch_drop_range: List[int] = field(default_factory=lambda: [1, 8])   # channels zeroed per dropped window (uniform, inclusive): up to 8
    int_swap_p: float = 0.0                      # train only: chance the interferer of a window is replaced by a random other stimulus the subject heard (any except the attended one; KUL otherwise only mixes the real partner). 0 = off
    int_swap_diff_spk: bool = False              # interferer replacement: require another speaker than the attended stimulus's (False: any speaker, as TRUST-TSE)
    audio_sr: object = None                      # output rate (Hz) of the mixture / sources: null = the map's highest rate (TRACE); NeuroSpex: 8000; M3ANet: 14700
    eeg_sr: object = None                        # output rate (Hz) of the EEG windows: null = the map's own rate (64 Hz KUL / SparrKULee), no resampling; e.g. 128 resamples every window to 128 Hz (M3ANet). TRACE needs the native rate
    batch_size: int = 8
    num_workers: int = 4
    overrides: dict = field(default_factory=dict)    # keys of the encoder checkpoint's data config to change, e.g. {val_datasets: [sparr, kul], snr_db: [0, 0]}


@dataclass
class TSEModelCfg:
    """Architecture of arch TRACE: the NeuroSpex waveform encoder / decoder, NeuroHeed's DPRNN with its ReLU mask, the frozen EEG tower + a residual MLP on its output, and a choice of EEG fusion
    (see model/trace/tse_model.py). Defaults = the design of runs/tse_STFT_waveform_(4-1mix)_tempFiLMfus (no gate) and ..._tempFiLMfus_adv (gate): the fusion is the free choice."""
    grad_ckpt: bool = True                       # gradient checkpointing of the DPRNN blocks (training only): recompute each block in backward instead of storing its activations; less GPU memory for ~ +15-25% step time. false = off
    N: int = 64                                  # DPRNN bottleneck B (NeuroHeed)
    H: int = 128                                 # LSTM hidden size per direction
    K: int = 100                                 # DPRNN chunk length (frames at the encoder's fast rate, 800 / s at 8 kHz), hop K / 2
    n_blocks: int = 6
    attn_heads: int = 4                          # cross_attn fusion: attention heads
    fusion: str = "temporal_film"                # EEG fusion on the fast-rate encoder latent: 'temporal_film' (windowed GRU-FiLM, see tf_*) | 'film' (the EEG conditions a per-frame scale + shift of the latent) | 'linear' (Conv1d(2 -> 1) on [latent, EEG repeated to the fast rate]) | 'cross_attn' (audio queries, EEG keys / values)
    enable_lagband: bool = False                 # cross_attn: restrict each audio frame's attention to EEG frames within [-lag_past, +lag_future] s of it (EEG time minus audio time)
    lag_past: float = 0.25                       # lag band: seconds the EEG may precede the audio frame
    lag_future: float = 0.75                     # lag band: seconds the EEG may follow the audio frame
    fuse_kernel: int = 1                         # fusion linear: time kernel of the Conv1d(2 -> 1) (odd)
    tf_d_h: int = 64                             # fusion temporal_film: width of the compressed mixture / EEG projections and of the GRU input
    tf_gru_hidden: int = 64                      # fusion temporal_film: GRU hidden size per direction (the bottleneck of the conditioning)
    tf_eeg_dropout: float = 0.2                  # fusion temporal_film: dropout on the projected EEG
    tf_bottleneck: int = 0                       # fusion temporal_film: 0 = head is one Linear; > 0 = Linear-GELU-Linear through this width
    tf_expand: str = "interp"                    # fusion temporal_film: gamma / beta to the fast rate: 'interp' (linear) | 'repeat' (nearest 50 fps frame)
    kernel_win_size: int = 16                    # fusion temporal_film: taps K of the EEG window conv (50 fps frames; audio frame i sees EEG frames i .. i + K - 1, K = 16: 0 - 300 ms)
    kernel_initialization: str = "uniform"       # fusion temporal_film: init of the window: 'uniform' = 1/K on every tap | 'lag' = mean of 6 taps from tap 5 (100 - 220 ms), zero elsewhere
    mask_setup: str = "geometric"                # pair modes: how the gate g acts on the mask: 'linear' = z_enc + g (z_masked - z_enc) | 'geometric' = z_enc * mask^g (log-domain interpolation, no 1 - g floor on the mask). No new parameters: also usable at eval on a checkpoint (model.mask_setup=...)
    mask_eps: float = 1e-3                       # geometric: smooth floor of the log of the ReLU mask, exp(g log(m + eps)) - g eps (must be > 0: the mask can be exactly 0)
    eval_hard_gate: bool = False                 # pair modes: in EVALUATION (model.eval(): validation / test and eval_tse) binarise the gate, g = 1 if p >= 0.5 else 0 (training always uses the soft p)
    pair_dropout: float = 0.2                    # pair head: dropout of the head (on the hidden vector); training only
    pair_gate_detach: bool = True                # pair modes: the gate g (sigmoid of the head logit) is detached: only the BCE trains the head. False: SI-SDR / adv reach the head through g
    pair_zfused: str = "grad"                    # pair head: z_fused (the fused audio-EEG latent, LayerNorm + Linear + time mean) as an extra input of the pair head, zero-initialised: 'off' | 'detach' (BCE trains only the head) | 'grad' (BCE also reaches fuse / enc)
    eeg_mlp_hidden: int = 128                    # hidden width of the trainable 2-layer residual MLP (256 -> hidden -> 256, zero-init last layer) on the frozen EEG tower's output
    g_min: float = 0.01                          # pair modes: affine floor of the gate, g = g_min + (1 - g_min) sigmoid(logit), so g is in [g_min, 1] and the separator always gets gradient (0 = off)
    wave_Nx: int = 256                           # encoder channels = DPRNN width = fusion width
    wave_L: int = 20                             # encoder kernel / decoder frame in samples, stride / hop L / 2 (NeuroSpex: 20). Encoder frames / s = audio_sr / (L / 2) (800 at 8 kHz); audio_sr / (L / 2) / 50 must be a whole number (16 here)
    power: float = 0.3                           # power-law compression of the waveform, sign(x) |x / std|^power


# Keys of the removed STFT / Wav2Vec2 / rate-converter designs. The configs of the runs trained before the cleanup still carry them: a key is accepted when its value is the one the remaining design has
# (LEGACY_MODEL_FIXED) or when it never had an effect with the waveform encoder (LEGACY_MODEL_IGNORED); any other value asks for a removed design and is refused.
LEGACY_MODEL_FIXED = {"audio_encoder": "Waveform", "rate_converters": False, "eeg_mlp": True, "eeg_mlp_pos": "after"}
LEGACY_MODEL_IGNORED = ("C", "DPRNN_setup", "head_act", "phase_norm", "complex_res", "dec_in_norm", "out_norm", "audio_decoder_type")
LEGACY_TRAIN_IGNORED = ("loss_w_mag", "loss_w_ri")                     # weights of the removed STFT-MSE loss
LEGACY_TRAIN_FIXED = {"loss_w_mse": 0.0}


@dataclass
class NeuroSpexCfg:
    """Architecture of the NeuroSpex baseline (arch: neurospex), arXiv:2409.02489; the widths shared by several modules are one field (Nx)."""
    Nx: int = 256                                # speech embedding width: encoder output, decoder input, extractor width
    L: int = 20                                  # speech encoder kernel / decoder frame length (samples); stride, padding and decoder hop are L / 2
    Ny: int = 64                                 # EEG channels
    n_adcblocks: int = 6                         # EEG encoder: AdC blocks
    n_adcheads: int = 2                          # EEG encoder: attention heads per AdC block
    preconv_kernel_size: int = 8                 # EEG encoder: pre-convolution kernel
    dconv_kernel_size: int = 10                  # EEG encoder: depth-wise convolution kernel
    eeg_dropout: float = 0.1                     # EEG encoder dropout
    n_ca_blocks: int = 4                         # extractor: cross-attention + TCN pairs
    n_ca_heads: int = 1                          # extractor: cross-attention heads
    tcn_channels: int = 256                      # extractor: TCN hidden channels (H)
    tcn_kernel_size: int = 3                     # extractor: TCN kernel (P)
    n_tcn_depth: int = 4                         # extractor: dilated conv blocks per TCN (X)
    n_tcn_repeats: int = 3                       # extractor: TCN stacks per cross-attention block
    dropout: float = 0.1                         # extractor dropout
    causal: bool = False                         # extractor: causal convolutions


@dataclass
class M3ANetCfg:
    """Architecture of the M3ANet baseline (arch: m3anet), model/m3anet (taken from github.com/fchest/M3ANet). Everything that was hard-wired for the original
    Cocktail Party windows (29184 samples at 14.7 kHz, 128 EEG features, 1624 frames, 270 EEG frames) is derived from the data: the window length is data.seg_s * data.audio_sr,
    the sampling rate is data.audio_sr, the number of EEG channels is eeg_channels, the frame counts follow from the window length (see M3ANET.frame_counts)."""
    L1: float = 0.0025                           # speech encoder kernel lengths (s) of the 4 scales: kernel = int(L * audio_sr) samples; the stride is kernel(L1) / 2 for every scale
    L2: float = 0.005
    L3: float = 0.01
    L4: float = 0.02
    enc_channel: int = 128                       # speech encoder channels / DPRNN input width
    feature_channel: int = 64                    # EEG encoder / DPRNN hidden width
    encoder_kernel_size: int = 8                 # EEG encoder: projection kernel (stride 4)
    layers: int = 4                              # dual-path RNN blocks
    rnn_type: str = "LSTM"
    norm: str = "ln"
    K: int = 250                                 # DPRNN chunk length (frames), hop K / 2
    dropout: float = 0.0
    bidirectional: bool = True
    CMCA_kernel: int = 3                         # cross-modal cross-attention: depth-wise conv kernel
    CMCA_layer_num: int = 3                      # cross-modal cross-attention layers
    eeg_channels: int = 64                       # EEG channels fed to the model (the model was published with 128 delta-phase / gamma-power features; our maps have 64 channels)


@dataclass
class TSEOptimCfg:
    lr: float = 5e-4
    lr_min: float = 1e-5                         # floor of the cosine schedule: the learning rate decays from lr to lr_min and stays there (warmup is unchanged)
    wd: float = 1e-2
    warmup_steps: int = 1000
    clip: float = 5.0
    amp: str = "fp16"                            # none | fp16 | bf16
    accum_steps: int = 1                         # gradient accumulation: micro-batches (data.batch_size each, per GPU) per optimizer step; effective batch = batch_size x world x accum_steps. Everything else (warmup_steps, steps_per_epoch, lr schedule, logged step) counts optimizer steps
    pair_wd: float = 0.1                         # pair head: weight decay (AdamW) of the head's conv / linear weights (a, b stay at 0; the other parameters use wd)


@dataclass
class TSETrainCfg:
    epochs: int = 30
    out_dir: str = "runs/tse"
    seed: int = 0
    resume: bool = True                          # pick up <out_dir>/last.pt if present
    log_every: int = 50                          # console line / wandb train curves every this many optimizer steps 
    steps_per_epoch: object = 0                  # int > 0: CAP on the epoch length: an epoch = min(the data's own length in steps, this many steps) (val / test, the attention maps and the epoch checkpoint come after each); null (None) or 0 = no cap: an epoch is one pass over every training window (data.epoch_anchors / dataset_weights still set the size of a weighted epoch)
    controls_plot: bool = True                   # every val / test run also evaluates the EEG controls (zeros, noise, and for the pair-head losses the shifted donor EEG) on the same windows and logs the eval_tse scatter_<split>_controls figure to wandb (2 extra forwards per window; false = off)
    controls_every: int = 1                      # controls_plot: only every this many epochs (the extra zeros / noise forwards and the figure cost evaluation time)
    train_eval_windows: int = 0                  # > 0: every epoch also evaluate this many TRAIN windows (fixed seeded subset) exactly like val / test (model.eval(), slot-edge windows, no swap / channel dropout, seeded unpaired donors); logged as train_eval/<ds>/..., comparable to val / test
    eval_max_batches: int = 0                    # 0 = the whole val / test set at every epoch (set small for smoke tests)
    loss_w_ce: float = 1.0                       # weight of the paired / unpaired BCE (loss: sisdr+pair_ce)
    n_negs: int = 8                              # loss sisdr+pair_ce / pair_adv, train only: NEGATIVE EEG windows per anchor (all drawn by one call, Data/tse_dataset.py): each is zeros | gaussian noise | an unpaired real EEG window (time-locked or not) with equal probability, the real ones from a stimulus that is neither the attended nor the interferer (KUL: not trial i nor i +- 4). The negatives are forwarded in minibatches of data.batch_size rows. val / test keep the single unpaired EEG
    loss: str = "sisdr"                          # 'sisdr' = train on -SI-SDR only | 'sisdr+pair_ce' | 'sisdr+pair_adv' (pair_ce + adversarial term, g trained end to end, see train_tse.py) | 'sisdr+nce' (arch m3anet: -SI-SDR + loss_w_nce * InfoNCE between the EEG and the audio-mask features, as in the published M3ANet)
    loss_w_nce: float = 3.0                      # loss sisdr+nce: weight of the InfoNCE term (M3ANet: 3)
    nce_tau: float = 0.1                         # loss sisdr+nce: InfoNCE temperature (M3ANet: 0.1)
    sisdr_domain: str = "wave"                   # domain of the SI-SDR of the TRAINING loss (and the train/* logs): 'wave' = the decompressed waveform vs the raw reference (as always) | 'compressed' = the model's power-compressed estimate vs the power-compressed reference (and mixture, for the adversarial baseline), compressed with the mixture's std: no decompression in the loss path. Needs arch TRACE. Validation / test and eval_tse always score the decompressed waveform
    loss_w_sisdr: float = 1.0                    # weight of -SI-SDR (dB) in the training loss
    loss_w_adv: float = 0.0                      # loss sisdr+pair_adv: weight of the adversarial term on the unpaired rows, mean[relu(|dSDR_att| - m) + relu(|dSDR_int| - m)] (dSDR = SI-SDR vs the source minus that of the mixture); 0 = off
    adv_margin_db: float = 1.0                   # loss sisdr+pair_adv, m: the deviation (dB, either direction) from the mixture tolerated on the unpaired rows
    adv_ramp_steps: int = 1000                  # loss sisdr+pair_adv: after the warm phase the weight goes from adv_warm_w to loss_w_adv linearly over this many steps (0 = a jump)
    adv_warm_epochs: int = 0                    # loss sisdr+pair_adv: during the first adv_warm_epochs epochs the adv weight is adv_warm_w, afterwards loss_w_adv (0 = no warm phase)
    adv_warm_w: float = 0.0                     # loss sisdr+pair_adv: the adv weight of the warm phase


@dataclass
class AttnMapCfg:
    enabled: bool = True
    n_windows: int = 5                           # contiguous, non-overlapping windows of ONE fixed random trial per split (val, test)
    seed: int = 0                                # picks the trial; the same trial and windows are used at every epoch


@dataclass
class TSEWandbCfg:
    enabled: bool = True
    project: str = "eeg-tse"
    entity: str = None
    name: str = None
    tags: List[str] = field(default_factory=list)


@dataclass
class TSEConfig:
    enc_ckpt: str = ""                           # contrastive checkpoint (best.pt): frozen EEG tower + data config. Not used by arch neurospex (trained from scratch: set the data settings in data.overrides)
    arch: str = "TRACE"                          # extractor: 'TRACE' (model/trace/tse_model.trace, frozen contrastive EEG tower) | 'neurospex' (baseline, model/neurospex, trained from scratch; needs train.loss: sisdr) | 'm3anet' (baseline, model/m3anet, from scratch; train.loss: sisdr | sisdr+nce)
    data: TSEDataCfg = field(default_factory=TSEDataCfg)
    model: TSEModelCfg = field(default_factory=TSEModelCfg)                     # arch TRACE
    neurospex: NeuroSpexCfg = field(default_factory=NeuroSpexCfg)               # arch neurospex
    m3anet: M3ANetCfg = field(default_factory=M3ANetCfg)                        # arch m3anet
    optim: TSEOptimCfg = field(default_factory=TSEOptimCfg)
    train: TSETrainCfg = field(default_factory=TSETrainCfg)
    attn_map: AttnMapCfg = field(default_factory=AttnMapCfg)
    wandb: TSEWandbCfg = field(default_factory=TSEWandbCfg)

    @classmethod
    def from_dict(cls, d):
        cfg = cls()
        for sec, vals in (d or {}).items():
            if not hasattr(cfg, sec):
                raise KeyError(f"unknown config section '{sec}'")
            if sec in ("enc_ckpt", "arch"):
                setattr(cfg, sec, vals)
                continue
            sub = getattr(cfg, sec)
            for k, v in (vals or {}).items():
                if (sec, k) in [("model", x) for x in LEGACY_MODEL_IGNORED] + [("train", x) for x in LEGACY_TRAIN_IGNORED]:      # removed options that never had an effect on the waveform design
                    continue
                fixed = {("model", x): y for x, y in LEGACY_MODEL_FIXED.items()} | {("train", x): y for x, y in LEGACY_TRAIN_FIXED.items()}
                if (sec, k) in fixed:                                  # removed options with one remaining value: older configs still load, a request for the removed design does not
                    if v != fixed[(sec, k)]:
                        raise ValueError(f"'{sec}.{k}: {v!r}' asks for a removed design: only the waveform TRACE remains ({sec}.{k} = {fixed[(sec, k)]!r}); the STFT / Wav2Vec2 / rate-converter code is gone")
                    continue
                if (sec, k) in (("model", "mag_mask"),             # removed option (the CMGAN-style unbounded PReLU mask is the only one now)
                                ("model", "mix_gain"), ("model", "deep_dec"),                                  # removed option (the decoder no longer sees the mixture)
                                ("train", "unpaired_p"), ("train", "unpaired_cap_db"), ("train", "neg_types"), ("train", "swap"), ("train", "unpaired_min_shift_s"), ("model", "pair_feat"), ("optim", "pair_lr_mult")):    # removed: the null-example loss (mixture target) no longer exists; old configs still load
                    continue
                if not hasattr(sub, k):
                    raise KeyError(f"unknown config key '{sec}.{k}'")
                if (sec, k) == ("data", "map_csv") and isinstance(v, str) and not os.path.exists(v) and os.path.exists(os.path.join("Data", os.path.basename(v))):
                    v = os.path.join("Data", os.path.basename(v))   # legacy checkpoints: the trial maps moved from the repo root to Data/
                setattr(sub, k, v)
        return cfg

    @classmethod
    def from_yaml(cls, path, overrides=()):
        d = (yaml.safe_load(open(path)) if path else {}) or {}
        for o in overrides:                       # "section.key=value" (or "enc_ckpt=path"), value parsed as YAML
            key, val = o.split("=", 1)
            if "." in key:
                sec, k = key.split(".", 1)
                d.setdefault(sec, {})[k] = yaml.safe_load(val)
            else:
                d[key] = yaml.safe_load(val)
        return cls.from_dict(d)

    def to_dict(self):
        return copy.deepcopy(dataclasses.asdict(self))

    def encoder_config(self, ck_config):
        """The contrastive Config of the checkpoint with this config's data overrides applied (batch size, workers, extra keys); ck_config None = no checkpoint (the baseline): defaults + overrides."""
        enc = Config.from_dict(ck_config) if ck_config else Config()           # no checkpoint (arch neurospex): the contrastive defaults + data.overrides below
        if not ck_config:
            enc.data.seg_s = float(self.data.seg_s)
        enc.data.batch_size, enc.data.num_workers = self.data.batch_size, self.data.num_workers
        enc.data.map_csv = self.data.map_csv
        enc.tower_seg_s = float(enc.data.seg_s)       # the window length the EEG tower was trained on (the checkpoint's)
        enc.data.seg_s = float(self.data.seg_s)
        assert enc.data.seg_s <= enc.tower_seg_s or abs(enc.data.seg_s / enc.tower_seg_s - round(enc.data.seg_s / enc.tower_seg_s)) < 1e-6, \
            f"data.seg_s={enc.data.seg_s} must be <= {enc.tower_seg_s} s or a multiple of it (the EEG tower is run on {enc.tower_seg_s} s chunks)"
        assert self.data.overlap_s is None or self.data.hop_s is None, "set either data.overlap_s or data.hop_s, not both"
        if self.data.overlap_s is not None:
            ov = float(self.data.overlap_s)
            assert 0 <= ov < enc.data.seg_s, f"data.overlap_s={ov} must be in [0, seg_s={enc.data.seg_s})"
            enc.data.hop_s = enc.data.seg_s - ov
        if self.data.hop_s is not None:
            enc.data.hop_s = self.data.hop_s
        for k, v in self.data.overrides.items():
            if not hasattr(enc.data, k):
                raise KeyError(f"unknown data key '{k}'")
            setattr(enc.data, k, v)
        enc.train.seed = self.train.seed
        return enc

    def dataset_names(self, key="ds"):
        """Names of the datasets used, checked against the `dataset` column of the map. key: 'ds' (training), 'val_ds' or 'test_ds' (null = same as `ds`).
        'all' = every dataset in the map."""
        import csv
        avail = sorted({r["dataset"] for r in csv.DictReader(open(self.data.map_csv))})
        ds = getattr(self.data, key)
        ds = self.data.ds if ds is None else ds
        names = avail if ds == "all" else [ds] if isinstance(ds, str) else list(ds)
        bad = [n for n in names if n not in avail]
        assert names and not bad, f"data.{key}={ds!r}: unknown dataset {bad}, the map has {avail}"
        return names

    def build_dataset(self, enc, split, only=None, unpaired=False, eval_mode=False, n_negs=0):
        """TSEDataset on `data.map_csv` for this split ('train' | 'val' | 'test'); enc = self.encoder_config(...)."""
        from Data.tse_dataset import TSEDataset
        d, d_audio_sr = enc.data, self.data.audio_sr
        hop = self.data.eval_hop_s if ((split != "train" or eval_mode) and self.data.eval_hop_s is not None) else d.hop_s
        return TSEDataset(map_csv=d.map_csv, split=split, seg_s=d.seg_s, hop_s=hop,
                          snr_db=d.snr_db if isinstance(d.snr_db, dict) else tuple(d.snr_db), audio_rms=d.audio_rms, eeg_norm=d.eeg_norm,
                          require_diff_speaker=d.require_diff_speaker, jitter=d.jitter != "none", seed=self.train.seed, dataset_filter=only,
                          swap_p=self.data.swap_p, ch_drop_p=self.data.ch_drop_p, ch_drop_range=tuple(self.data.ch_drop_range), unpaired=unpaired,
                          eval_mode=eval_mode, n_negs=n_negs, audio_sr=d_audio_sr, eeg_sr=self.data.eeg_sr,
                          int_swap_p=self.data.int_swap_p, int_swap_diff_spk=self.data.int_swap_diff_spk)
