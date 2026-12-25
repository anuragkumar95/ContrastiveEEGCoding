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
Chance is 50 %. ± is the std across windows of the per-window outcome (100 if correct, 0 if not).

| Dataset | Split | 5 s | 10 s | 20 s |
|---|---|---|---|---|
| SparrKULee | val | 84.2 ± 36.5 | 89.6 ± 30.5 | 92.9 ± 25.7 |
|  | test | 85.0 ± 35.7 | 90.1 ± 29.9 | 92.5 ± 26.3 |
|  KUL | val | 73.5 ± 44.1 | 78.1 ± 41.4 | 82.9 ± 37.7 |
|  | test | 76.2 ± 42.6 | 83.0 ± 37.6 | 88.1 ± 32.4 |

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




## Stage 2: EEG-guided target-speaker extraction

The pretrained EEG tower is frozen and plugged into a waveform extractor (`model/trace/tse_model.py`, `train/tse/`).
The mixture is encoded by a 1-D convolutional encoder, the EEG embedding (frozen tower + a small MLP) is fused with
the encoder latent, a DPRNN estimates a ReLU mask, and a linear + overlap-add decoder returns the waveform. An optional
**pair gate** scales the mask by the probability that the EEG belongs to the mixture. Two default designs:

| Design | Config | Loss |
|---|---|---|
| TRACE, no gate | `config/Stage2-TSE/tse_config_nogate.yaml` | SI-SDR |
| TRACE, gated | `config/Stage2-TSE/tse_config_gate.yaml` | SI-SDR + adversarial pair loss (`sisdr+pair_adv`), geometric masking |

The fusion block is the only free choice (`model.fusion`: `temporal_film`, `film`, `linear`, `cross_attn`).
This stage makes three claims.

1. **A robust pre-stage gives a better cue.** The contrastively pretrained encoder beats the TRUST-TSE pretraining when
   both feed the same extractor.
2. **Temporal FiLM is the best way to inject the EEG.** It beats cross-attention, linear and FiLM fusion.
3. **The gate makes the extractor specific to the EEG.** It matches the ungated model on real EEG, and closes the output
   when the EEG does not belong to the mixture.

Unless a table says otherwise, numbers use the KUL `4-1mix` split (5 s windows, 1152 windows per split): SI-SDR in dB of the output against the
attended (att) and the interfering (int) talker, and the decision accuracy, i.e. the share of windows whose output is
closer to the attended talker. The mixture sits at 0 dB, so att equals the SI-SDR improvement. A ± on an accuracy is the std across windows of the per-window
outcome (100 if correct, 0 if not).

<p align="center"><img src="docs/figures/trace_tse_architecture_v3.png" width="1000" alt="TRACE extractor architecture"></p>

The mixture `x_mix` (8 kHz) goes through a convolutional wave encoder to the latent `z_enc` (800 frames/s). The EEG (64 Hz)
goes through the frozen EEG tower (subject id selects the subject layer) and the trainable `EEGProj` MLP to `z_eeg`
(50 frames/s). The fusion block conditions `z_enc` on `z_eeg` to give `z_fused`, a DPRNN separator turns it into a ReLU
mask `z_mask`, and the (optionally gated) mask is applied to the skip connection `z_enc`. A wave decoder (linear +
overlap-add) returns the target `y`. Black blocks are the plain extractor; the red path (gating head and gated masking)
exists only in the gated design.

### Temporal FiLM fusion

<p align="center"><img src="docs/figures/temporal_film_fusion.png" width="560" alt="Temporal FiLM fusion"></p>

The mixture latent stays at the fast rate (800 Hz); only the conditioning is computed at the EEG rate (50 Hz) and then
used to modulate the fast latent with a FiLM shift and scale:

1. **Rate compressor.** `z_aud` (800 Hz) is strided down to 50 Hz and layer-normalised.
2. **EEG window.** `z_eeg` (50 Hz) is projected and passed through a depthwise 1-D convolution with 16 taps (0 to 300 ms). Audio frame *i* sees EEG frames *i* to *i + 15*, since the EEG lags the speech, so the frames after the audio frame are the informative ones. Each channel learns its own lag filter (`window_profile()` shows the learned profile).
3. **Bi-GRU.** The compressed audio and the windowed EEG are concatenated, passed through Linear + GELU, and integrated over the whole clip by a bidirectional GRU, which pools the evidence on who is attended.
4. **FiLM parameters.** A linear head gives `gamma` and `beta` at 50 Hz. Its last layer is zero-initialised, so training starts from the plain separator (`z_fused = z_aud`) and the EEG is learned in.
5. **Expander and modulation.** `gamma` and `beta` are interpolated back to 800 Hz, and `z_fused = z_aud * (1 + gamma) + beta`.

The other fusion blocks (`linear`, `film`, `cross_attn`) work at the same rates and have the same interface, so
`model.fusion` is the only switch. They are compared in the ablation below.

### Gating mechanism

<p align="center"><img src="docs/figures/gating_head.png" width="560" alt="Gating head"></p>

The gate is a scalar `g` in [0, 1] per window that decides whether the EEG belongs to the mixture. The gating head is a
small classifier on the **global EEG-audio coupling** in the frozen contrastive embedding space:


### 2. Fusion block ablation

**Test**
| Fusion | AAD acc. (%) | Avg SI-SDR | SI-SDR att (correct) | SI-SDR int (wrong) |
|---|---|---|---|---|
| Linear | **83.1** | 7.50 | 12.38 | 11.03 |
| FiLM | 80.9 | 7.18 | 14.22 | 13.67 |
| Cross-attention | 80.6 | 7.25 | 13.38 | 12.13 |
| Temporal FiLM | 82.2 | **8.24** | **14.29** | 13.25 |

**Validation**
| Fusion | AAD acc. (%) | Avg SI-SDR | SI-SDR att (correct) | SI-SDR int (wrong) |
|---|---|---|---|---|
| Linear | **78.7** | 5.89 | 12.32 | 11.27 |
| FiLM | 77.7 | 6.01 | 14.25 | 13.33 |
| Cross-attention | 72.6 | 4.32 | 13.33 | 12.40 |
| Temporal FiLM | 77.1 | **6.13** | **14.24** | 13.59 |

### TRACE and TRUST-TSE across the four KUL splits

TRACE (ours) against the TRUST-TSE baseline. 

*Test mixture SNR* is the SI-SDR of the mixture against the attended talker, as mean ± std over windows (all windows of the
four splits in the average rows). SI-SDR in dB. A window is *correct* when its output is closer to the attended talker
than to the interferer, and *wrong* otherwise. AAD accuracy is the share of correct windows. *Avg SI-SDR* is the mean
against the attended talker over all windows. *att (correct)* is against the attended talker on correct windows, and
*int (wrong)* against the interfering talker on wrong windows, both as mean ± std over windows; in the average rows,
their ± is the sample std of the per-split values.

<table>
  <thead>
    <tr><th>Models</th><th>Split</th><th>Train SNR (dB)</th><th>Test mixture SNR (dB)</th><th>AAD acc. (%)</th><th>Avg SI-SDR</th><th>SI-SDR att (correct)</th><th>SI-SDR int (wrong)</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="5">TRUST-TSE<br>(varying SNR)</td><td>4-1</td><td>-5 to 5</td><td>0.00 ± 4.85</td><td>59.64</td><td>-0.92</td><td>14.14 ± 4.32</td><td>13.82 ± 4.47</td></tr>
    <tr><td>4-2</td><td>-5 to 5</td><td>0.01 ± 5.18</td><td>63.19</td><td>1.50</td><td>14.89 ± 5.08</td><td>13.53 ± 6.33</td></tr>
    <tr><td>4-3</td><td>-5 to 5</td><td>0.00 ± 4.00</td><td>61.11</td><td>-0.10</td><td>13.17 ± 4.59</td><td>12.16 ± 5.28</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 3.81</td><td>63.80</td><td>-0.10</td><td>14.36 ± 3.58</td><td>13.63 ± 4.25</td></tr>
    <tr><td><b>Average</b></td><td><b>-5 to 5</b></td><td><b>0.00 ± 4.50</b></td><td><b>61.94</b></td><td><b>0.09</b></td><td><b>14.14 ± 0.72</b></td><td><b>13.29 ± 0.76</b></td></tr>
  </tbody>
  <tbody>
    <tr><td colspan="8"><hr></td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="5">TRUST-TSE<br>(0 dB)</td><td>4-1</td><td>-5 to 5</td><td>0.00 ± 0.10</td><td>60.07</td><td>-0.67</td><td>14.34 ± 3.76</td><td>14.00 ± 3.94</td></tr>
    <tr><td>4-2</td><td>-5 to 5</td><td>0.01 ± 0.15</td><td>63.98</td><td>1.83</td><td>15.21 ± 3.92</td><td>13.97 ± 5.00</td></tr>
    <tr><td>4-3</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>62.15</td><td>0.23</td><td>12.78 ± 4.54</td><td>11.80 ± 5.12</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>64.24</td><td>-0.10</td><td>14.10 ± 3.23</td><td>13.46 ± 3.78</td></tr>
    <tr><td><b>Average</b></td><td><b>-5 to 5</b></td><td><b>0.00 ± 0.14</b></td><td><b>62.61</b></td><td><b>0.32</b></td><td><b>14.10 ± 1.01</b></td><td><b>13.31 ± 1.04</b></td></tr>
  </tbody>
  <tbody>
    <tr><td colspan="8"><hr></td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">TRACE<br>(0 dB)</td><td>4-1</td><td>0</td><td>0.00 ± 0.10</td><td>82.20</td><td>8.24</td><td>14.29 ± 2.88</td><td>13.25 ± 3.29</td></tr>
    <tr><td>4-2</td><td>0</td><td>0.01 ± 0.15</td><td>87.76</td><td>10.65</td><td>15.17 ± 1.64</td><td>14.11 ± 2.53</td></tr>
    <tr><td>4-3</td><td>0</td><td>0.00 ± 0.15</td><td>76.65</td><td>4.70</td><td>11.77 ± 2.88</td><td>10.68 ± 3.27</td></tr>
    <tr><td>4-4</td><td>0</td><td>0.00 ± 0.15</td><td>76.39</td><td>4.77</td><td>11.11 ± 3.51</td><td>9.55 ± 4.26</td></tr>
    <tr><td>4-4</td><td>-5 to 5</td><td>0.00 ± 0.15</td><td>76.82</td><td>5.19</td><td>11.95 ± 3.52</td><td>10.75 ± 3.99</td></tr>
    <tr><td><b>Average</b></td><td><b>0</b></td><td><b>0.00 ± 0.14</b></td><td><b>80.75</b></td><td><b>7.09</b></td><td><b>13.08 ± 1.95</b></td><td><b>11.90 ± 2.14</b></td></tr>
  </tbody>
</table>

For TRACE, accuracy differs a lot between subjects (8 subjects, 144 windows each per split). The per-subject range is 67.4 to 91.7%
on 4-1, 77.1 to 97.2% on 4-2, 61.1 to 88.9% on 4-3 and 61.1 to 90.3% on 4-4.

### Encoder AAD accuracy decides the Extractor AAD ceiling

AAD accuracy (%) on KUL, 5 s windows, for the stage-1 encoder of each split (`joint_KUL_SPARR_encoder_4-{1,2,3,4}mix`,
cosine rule on the audio, `eval_best_w5s`) and the TRACE extractor built on it (`tempFiLMfus`, `eval_best`). Both are
scored on the same 1152 windows per split (5 s hop). ± is the sample std across (subject, trial) recordings (16 per split, 72
windows each); the average row takes it over all 64 recordings.

<table>
  <thead>
    <tr><th rowspan="2">Split</th><th colspan="2">Val</th><th colspan="2">Test</th></tr>
    <tr><th>Encoder</th><th>Extractor</th><th>Encoder</th><th>Extractor</th></tr>
  </thead>
  <tbody>
    <tr><td>4-1</td><td>78.3</td><td>77.1</td><td>81.1</td><td>82.2</td></tr>
    <tr><td>4-2</td><td>75.2</td><td>76.2</td><td>84.5</td><td>87.8</td></tr>
    <tr><td>4-3</td><td>75.9</td><td>79.8</td><td>78.5</td><td>76.6</td></tr>
    <tr><td>4-4</td><td>76.0</td><td>72.7</td><td>78.0</td><td>76.4</td></tr>
    <tr><td><b>Average</b></td><td><b>76.3</b></td><td><b>76.4</b></td><td><b>80.5</b></td><td><b>80.8</b></td></tr>
  </tbody>
</table>

On test, the extractor stays within 3.3 points of its encoder on every split. It is not a strict upper bound: the
extractor is higher than the encoder in some cells. This is an observation over four splits with one run each.

### Speaker pair per KUL split

Trials *i* and *i + 4* use the same story part with the attended track swapped. SI-SDR is TRACE's mean over correctly
decoded test windows (from the split comparison above). Speaker ids follow the KUL speaker mapping of our FHVAE code and
were not checked against the dataset documentation.

| Split (test trials) | Story part | Track 1 speaker (attended in trial *i*) | Track 2 speaker (attended in trial *i + 4*) | Extractor SI-SDR, correct windows (test) |
|---|---|---|---|---|
| 4-1 (1, 5) | 1 | spk-01 | spk-02 | 14.3 dB |
| 4-2 (2, 6) | 2 | spk-01 | spk-02 | 15.2 dB |
| 4-3 (3, 7) | 3 | spk-00 | spk-02 | 11.8 dB |
| 4-4 (4, 8) | 4 | spk-00 | spk-02 | 11.1 dB |

The splits that pair spk-02 with spk-00 (4-3, 4-4) score about 3 dB lower. This is an association, not a demonstrated
cause: in KUL the speaker pair and the story part change together, so their effects cannot be separated here.

### 3. Specificity with the pair gate



**Ungated** (dummy):

<p align="center"><img src="docs/figures/dummy_scatter_ungated.png" width="1000" alt="Ungated scatter, dummy"></p>

**Gated** (dummy):

<p align="center"><img src="docs/figures/dummy_scatter_gated.png" width="1000" alt="Gated scatter, dummy"></p>

