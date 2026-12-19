# TRACE: Temporally-aligned, Robust, Attention-aware Contrastive EEG encoder

**TRACE** pretrains an EEG encoder with a contrastive objective so that its embeddings *trace* the speech the listener
is attending to: aligned in time, selective to the attended talker, and invariant to the subject.

EEG-assisted target-speaker extraction is only as good as the neural cue it receives. When the EEG
encoder is trained end-to-end with an SI-SDR objective, the extractor can learn to ignore it: feeding
random noise or all-zero EEG barely changes the output, and the EEG embeddings collapse into constant
bands. This repository decouples the problem. **It pretrains the EEG encoder on its own, with a
contrastive objective, so that its embeddings are selective to the speech the listener is actually
attending to.** The pretrained encoder is then plugged into a downstream target-speaker-extraction
(TSE) model, whose results are reported at the end of this README.

The encoder is aligned with audio embeddings from a frozen wav2vec 2.0 model. Three kinds of
negative pairs, each differing from its positive in exactly one factor, force the representation to
encode (1) *when*, (2) *which talker*, and (3) *not which subject*.

<p align="center"><img src="docs/figures/architecture.png" width="900" alt="Two-tower architecture"></p>

## Method

### Architecture

Two towers map both modalities to a common 50 Hz embedding sequence (`d = 256`), so frame *i* of the EEG and
frame *i* of the audio cover the same 20 ms.

| Tower | Input | Layers | Output |
|---|---|---|---|
| EEG tower (trainable) | `(B, T, 64)` at 64 Hz | resample to 150 Hz, `EEGPatchEncoder` (strided conv, 150 Hz to 50 Hz), per-subject layer, `EEGEncoder` (conv + 6 `ADCBlock`s) | `(B, T', 256)` |
| Audio tower | `(B, N)` at 16 kHz | frozen wav2vec 2.0 (XLSR-53, mean of hidden states 14 to 18), linear, LayerNorm | `(B, T', 256)` |

Similarity between an EEG window `e` and an audio window `a` is the mean frame-wise cosine, scaled by a
learnable temperature:


### Three pair types

Every training anchor is an EEG window of subject *s*, trial *r* and time *t*, paired with the audio of
the talker the subject attended. The dataset builds a group of mutually-negative windows around each
anchor, so no in-batch negatives are needed and every negative is controlled.

| Pair type | What changes | What it forces the encoder to learn | Loss |
|---|---|---|---|
| `time_shift` | the audio is taken from another time of the same trial | temporal correspondence between EEG and audio | symmetric InfoNCE over a group of 6 (the anchor and 5 shifted windows, 2.5 to 5 s away, at least 0.75 s apart) |
| `attn_swap` | the EEG was recorded while attending a different talker, same subject and time | the attention decision itself: the mixture is identical, so only the EEG can say which talker is attended | symmetric InfoNCE over the anchor and up to 5 other stimuli (the other talker of the mixture is always included when the subject heard it) |
| `sub_inv` | EEG vs EEG: another subject on the same trial (positive) vs the same other subject on a different trial (negative) | differences that reflect attention and trial, not subject identity | triplet hinge, `relu(cos(a, -) - cos(a, +) + margin)`, margin 0.25 |

<table>
<tr>
<td align="center" width="33%"><img src="docs/figures/pair_time_shift.png" alt="time_shift pairs"><br><b>time_shift</b></td>
<td align="center" width="33%"><img src="docs/figures/pair_attn_swap.png" alt="attn_swap pairs"><br><b>attn_swap</b></td>
<td align="center" width="33%"><img src="docs/figures/pair_sub_inv.png" alt="sub_inv pairs"><br><b>sub_inv</b></td>
</tr>
</table>

The total loss is the weighted mean `(w_time_shift * L_time_shift + w_attn_swap * L_attn_swap + w_sub_inv * L_sub_inv) / 3`.
Each term is back-propagated on its own forward pass and the gradients are accumulated before a single optimiser step.
Two optional extras are off by default: an AAD loss over the batch (`model.w_c3`) and an auxiliary left/right
attended-side classifier (`model.add_direction_classification`).

KUL also supports a stricter swapped-attention variant (`data.swap_pairs: true`, see
`config/Stage1-Contrastive/config_contrastive_joint_swap.yaml`): the negatives are then the audio of the other talker of the
same recorded mixture, at the anchor time and at the time-shifted positions.

### Data and splits

Both datasets are trained jointly (75 % SparrKULee, 25 % KUL per epoch), with separate subject layers.
All splits are **trial-disjoint**: a recording used for validation or testing is never seen in training.

| Dataset | Train | Val | Test | Hours |
|---|---|---|---|---|
| KUL | 96 | 16 | 16 | 12.8 |
| SparrKULee | 495 | 85 | 85 | 158.4 |

(number of recordings per split). The trial maps with the `split` column live in `Data/`
(`joint_trial_map_final.csv` is the main one; `_4-1` to `_4-4` hold out trial *i* for validation and trial
*i+4* for test for every KUL subject; `_subjsplit` holds out whole subjects: 87 train, 7 val, 7 test). The main map has 101 subjects, each with one
validation trial and one test trial.

## Results

The numbers and figures below come from one joint SparrKULee + KUL run (5 s windows with a 3 s hop, 5 time-shift
negatives 2.5 to 5 s away and at least 0.75 s apart, batch 32, 25 000 anchors per epoch, AdamW at 1e-4; the full
settings are in that run's `config.json`). They are from its best checkpoint, epoch 26 (best validation loss and best
AAD accuracy coincide). Validation and test sets are one held-out trial per subject, so the subjects are seen in
training but the recordings are not.

### Auditory attention decoding with a plain cosine rule

For a decision window, the model picks the talker whose audio embedding has the higher cosine similarity with
the EEG embedding. No classifier is trained: this directly measures how selective the embedding is.
Chance is 50 %.

| Dataset | Split | 5 s | 10 s | 20 s |
|---|---|---|---|---|
| SparrKULee | val | 84.2 | 89.6 | 92.9 |
|  | test | 85.0 | 90.1 | 92.5 |
|  KUL | val | 73.5 | 78.1 | 82.9 |
|  | test | 76.2 | 83.0 | 88.1 |

Across the four KUL cross-trial splits (`4-1` to `4-4`) the encoder reaches an average of **75.6 / 78.8 / 87.1 %**
on the test trials for 5 / 10 / 20 s windows, compared with 62.3 / 65.1 % at 5 / 10 s for TRUST-TSE
(KUL, as reported in that work), which uses the same trial-disjoint protocol.

### Time-shift alignment

<p align="center"><img src="docs/figures/lag_heatmap.png" width="900" alt="Lag heatmaps"></p>

Cosine similarity between each EEG window and audio shifted by a lag (left: per-window heatmaps for subjects S02
and S14, held-out trials; right: average over windows). The **attended** audio gives by far the sharpest peak at lag 0.
The interfering audio, which is part of the same mixture, shows only a much smaller peak, and random audio none, so the
embedding encodes both the temporal alignment and which talker is attended.

### Attention swap

<p align="center"><img src="docs/figures/swap_timecourse.png" width="900" alt="Swap time course"></p>

For a KUL subject (S15) who listened to the same mixture twice while attending each talker in turn, the plot shows
the cosine similarity of each EEG segment to its aligned audio (solid) and to the swapped audio (dashed) over a
360 s recording. On the held-out trial pair the aligned audio is closer in about 85 % / 83 % of the windows
(one value per EEG recording); on training pairs it is 94 to 100 %.

### Similarity distributions

<p align="center"><img src="docs/figures/cos_distributions.png" width="700" alt="Cosine distributions"></p>

Positive and negative pairs of the held-out KUL validation trials separate for every pair type. The AAD panel is the
hardest case, as the attended and interfering audio belong to the same mixture.

### Subject invariance

<table>
<tr>
<td align="center"><img src="docs/figures/subject_tsne_first_epoch.png" width="380" alt="t-SNE, first epoch"><br>t-SNE, first epoch</td>
<td align="center"><img src="docs/figures/subject_tsne_final_epoch.png" width="380" alt="t-SNE, final epoch"><br>t-SNE, final epoch</td>
<td align="center"><img src="docs/figures/subject_classification.png" width="380" alt="Subject classification over epochs"><br>subject classification per epoch</td>
</tr>
</table>

t-SNE of 800 pooled EEG embeddings from held-out trials (16 KUL subjects, one colour each). At the first epoch the
embeddings cluster by subject; at the final epoch the clusters are mixed. The right panel gives the accuracy of
identifying the subject from averaged embeddings (chance 6.2 %), which falls steadily over the epochs while the
AAD accuracy rises. The encoder is learning to drop subject identity while keeping attention information.

### Target speaker extraction: gated vs. ungated

<p align="center"><img src="docs/figures/gated_ungated_table.png" width="800" alt="SI-SDR of the gated and ungated extractor for different EEG inputs"></p>

SI-SDR (dB) of the output against the attended (att) and the interfering (int) speaker on the KUL windows, reported as
val/test. "Gated" is the extractor with the pair head that closes the mask when the EEG does not belong to the mixture;
"ungated" has no pair head. With real EEG both reach the same att (3.5 / 4.1-4.3 dB) and the gate raises int by about 4 dB (more leakage of the interferer).
With zero or noise EEG the gated output is near-silent (about 0 dB for both speakers), while the ungated one still
extracts a speaker. For unpaired EEG (another subject, or another trial) neither model separates the speakers, but the
gate lifts both values by about 2-3 dB.

## Quick start

```bash
# multi-GPU on the cluster (edit --config inside): rerunning resumes from <train.out_dir>/last.pt
sbatch train_contrastive.sh

# or directly
python train/contrastive/train_contrastive.py --config config/Stage1-Contrastive/config_contrastive_joint_v2.yaml [section.key=value ...]
torchrun --standalone --nproc_per_node=2 train/contrastive/train_contrastive.py --config config/Stage1-Contrastive/config_contrastive_joint_v2.yaml
```

Only the settings that change between runs are in the YAML configs (`train/contrastive/config.py` lists every
option and its default). Command-line overrides use `section.key=value`, e.g. `optim.lr=3e-4`.

Each run writes to `train.out_dir`: `best.pt` (highest validation `aad_acc`), `best_loss.pt` (lowest validation `infonce_loss`), `last.pt` (resume point),
`log.jsonl`, `config.json`, and per-epoch diagnostics (`cos_sim_maps/`, `clusters/`, `subject_maps/`,
`eeg_embeddings/`, `time_shift/`). Metrics are logged to wandb as `train/*` per step and `val/<dataset>/*`,
`test/<dataset>/*` per epoch: `infonce_loss`, `infonce_loss_{time_shift,attn_swap,sub_inv}`,
`acc_{time_shift,attn_swap,sub_inv}`, `acc_swap` and `aad_acc`.

## Repository layout

```
train_contrastive.sh        launch script (slurm)
train/contrastive/          trainer.py, train_contrastive.py, config.py, diagnostics.py (plots), cos_map.py, embed_plot.py
eval/contrastive/           eval_aad.py (legacy dataset path), eval_windows.sh
model/trace/                contrastive_encoders.py, audio_modules.py (wav2vec2 tower + waveform encoder / decoder), eeg_modules.py (EEG patch encoder, EEG encoder, EEGTower), contrastive_loss.py (losses);
                            TSE: tse_model.py (TRACE), dprnn.py, fusion.py
Data/                       pair_dataset.py (the pair groups), trial maps and splits
config/Stage1-Contrastive/  YAML configs of the contrastive pretraining
config/Stage2-TSE/          YAML configs of the TSE stage
docs/figures/               figures used in this README
```

## Coming next

Further control experiments for the extractor (more datasets and ablations of the pair head). The current controls
(paired, unpaired, zero and noise EEG) are reported below and in *Target speaker extraction: gated vs. ungated*.

## Target speaker extraction results

The pretrained EEG encoder is used in an extractor (`train/tse`, `model/trace/tse_model.py`). The results below were obtained with the
earlier STFT-domain version of the extractor (since removed); the current code is the waveform TRACE: the NeuroSpex waveform
encoder / decoder, NeuroHeed's DPRNN with a ReLU mask on the encoder latent, the frozen EEG tower + a residual MLP, and a
choice of EEG fusion (`model.fusion`: `temporal_film`, `film`, `linear`, `cross_attn`). Its two default designs are
`config/Stage2-TSE/tse_config_nogate.yaml` (SI-SDR loss only) and `config/Stage2-TSE/tse_config_gate.yaml` (pair gate, `sisdr+pair_adv`,
`mask_setup` `geometric` or `linear`). Two variants
are compared on the KUL mixtures with the real, paired EEG (5 s windows, 1152 windows per split):

- **Ungated**: trained with the SI-SDR loss only (`tse_STFT_final`).
- **Gated**: additionally trained with a pair head that closes the mask when the EEG does not belong to the
  mixture (`tse_STFT_final_linear_pair-adv6-2`).

| Model | Split | SI-SDR att (dB) | SI-SDR int (dB) | att − int (dB) | Decision acc. |
|---|---|---|---|---|---|
| Ungated | val | 3.48 | −13.24 | 16.72 | 73.2 % |
| Ungated | test | 4.11 | −13.87 | 17.98 | 74.8 % |
| Gated | val | 3.47 | −9.06 | 12.52 | 73.5 % |
| Gated | test | 4.25 | −9.89 | 14.13 | 76.0 % |

SI-SDR improvement over the mixture equals the att value (the mixture is at 0.0 dB). Decision accuracy is the share of
windows whose output is closer to the attended than to the interfering speaker. The two variants extract the attended
speaker equally well from real EEG; the gate's benefit shows on the control inputs (zero, noise, unpaired EEG), see the
table above.

### Scatter plots with and without the gate

Each point is one window: x = SI-SDR against the attended speaker, y = SI-SDR against the interferer (blue: attended
speaker extracted, orange: interferer extracted). The histogram above each panel is the density of the x values.
Columns are the EEG inputs: real, zeros, noise, unpaired (another subject) and other-trial EEG.

**Ungated** (`tse_STFT_final`), validation:

<p align="center"><img src="docs/figures/tse_ungated_scatter_val_controls.png" width="900" alt="Ungated, validation"></p>

**Gated** (`tse_STFT_final_linear_pair-adv6-2`), validation:

<p align="center"><img src="docs/figures/tse_gated_scatter_val_controls.png" width="1100" alt="Gated, validation"></p>

Test split: [ungated](docs/figures/tse_ungated_scatter_test_controls.png), [gated](docs/figures/tse_gated_scatter_test_controls.png).
Without the gate the wrong-speaker windows sit at about −22 dB and the right ones at about +13 dB, also for zero and
noise EEG. With the gate, the zero and noise outputs collapse to about 0 dB, and a share of the real-EEG windows (about
20 %) is pulled towards 0 dB as well.
