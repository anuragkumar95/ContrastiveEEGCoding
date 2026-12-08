# Continuity prior ("language model") for EEG-guided attended-speech extraction

**Status:** design notes only, nothing implemented. First written 2026-11-27.
**One-line summary:** add an autoregressive *prior* branch (like an ASR language model) next to the EEG+mixture *evidence* branch (like the acoustic model), working in latent space, with the AR loop running *across 5 s windows* via a carried latent prefix, so that the attended talker stays consistent when the EEG alone gives no clear clue.

---

## 0. Contents

1. Why: what the current model gives us
2. Probabilistic framing (and the double-counting trap)
3. ASR analogy
4. Architecture (latent version)
5. Input / output representation options (STFT, raw audio at 50 Hz, DAC tokens)
6. Where the AR comes from with 5 s windows (block-AR)
7. What a training batch looks like
8. Training recipe
9. Evaluation and tests
10. Cheap baseline to run first
11. Risks
12. Open questions / decisions
13. Next steps

---

## 1. Why: what the current model gives us

Evidence from `runs/joint_KUL_SPARR_encoder_7_(4-2)`, `swap_timecourse_epoch_005` (KUL, 4-2 split, 16 subjects, e1 = trial 2 (val), e2 = trial 6 (test), frame-mean cosine):

| Averaging unit | Mean attended-closer accuracy | Range over subjects |
|---|---|---|
| 5 s window | 68.5 % | S01 0.47 ... S15 0.83 |
| 10 s bin | 74.4 % | S01 0.50 ... S15 0.89 |

- Mean gap `cos(e, attended) - cos(e, other talker)` is about **0.043**; its std across windows is about **0.085** (about 2x the mean). Only the order of the two cosines matters for a decision, not their distance, but the gap is small relative to the noise.
- Doubling the averaging time helped, but less than independent noise would predict, so part of the error is slow and shared across windows. A continuity prior can remove random noise, not systematic bias.
- S01 stays at chance. A prior cannot fix a subject with no usable signal.
- The pooled cosine (cosine of the frame-averaged embeddings) is worse than the frame-mean cosine, and the old `acc_swap` was pooled. It now uses the frame-mean cosine and only fully held-out swap pairs (`trainer.py::_swap_acc`). `misc/replot_swap_timecourse.py --avg-s 10` redraws the plots with 10 s bins.

**Goal:** a temporal-continuity prior so the decoder keeps a stream consistent when the EEG evidence is weak at a given moment.

## 2. Probabilistic framing

The first formulation, `p(att | mix, eeg) * p(att | mix)`, double counts the prior. Use likelihood x prior instead:

    p(att | mix, eeg)  ∝  p(eeg | att, mix) * p(att | mix)

- A prior that depends on the mixture alone **cannot tell which talker is attended** (the two talkers are symmetric without EEG).
- What it *can* supply is temporal structure: attention persists, so identity (pitch, timbre, formants) changes slowly.
- So the prior continues a stream already chosen; the EEG branch chooses it.

## 3. ASR analogy

| ASR | Here |
|---|---|
| acoustic model: p(token_t \| acoustic frame) | **evidence branch (AM)**: p(y_t \| mixture, EEG) |
| language model: p(token_t \| previous tokens) | **continuity branch (prior)**: p(y_t \| previous y, mixture) |
| shallow fusion: log p_AM + lambda * log p_LM | **gated log-domain fusion** |

Differences from ASR that drive the design:

1. Audio is a weak "language": a prior over raw frames only learns smoothness. It becomes useful in a discrete/embedding space.
2. The prior must **see the mixture** (otherwise it predicts generic speech) but must **not see the EEG** (otherwise it can choose the talker).
3. **Exposure bias:** trained on the true past, run on its own past. A wrong early choice can lock in.
4. Without discrete units / pretrained tokenizers, the prior's benefit is mostly *acoustic* continuity (pitch contour, harmonic structure, formant tracks, timbre). This is the classic CASA continuity cue. It helps hold the talker, it does not predict the next word.

## 4. Architecture (latent version, preferred)

```
 EEG ─► e_t ─┐
             ├─► fuse ─► z_t^A (evidence latent) ──┐
 mix ─► m_t ─┘                                      ├─► gated fuse ─► z_t ─► decoder ─► speech
                                                    │        │
        z_<t (past fused latents) ─► prior ─► z^_t^B┘        │
              ▲                                              │
              └──────────────────────────────────────────────┘
                     feedback stays in latent space
```

- **A. Evidence branch (AM):** fuses mixture and EEG embeddings (reuse the existing contrastive encoders), recurrent/attentive state that accumulates evidence.
- **B. Continuity branch (prior):** autoregressive predictor over past fused latents, cross-attends to the mixture, **no EEG input**.
- **C. Fusion:** `log p_AM + lambda_t * log p_prior`; `lambda_t` = learned gate on EEG confidence (low when the EEG is clear, high when it is not).
- The fused latent feeds back into B; the audio decoder runs **once, outside the loop**.
- Split the latent into a **slow talker part** and a **fast content part**: the continuity prior acts on identity, content changes freely.

**Why latents instead of decoded output frames:** soft instead of hard errors, no decoding in the loop, cheaper training, talker identity gets its own slow variable, and it matches the embeddings the contrastive model already produces.

**Latent-specific risks:** collapse/drift unless grounded (see section 8); harder to inspect (keep per-frame decoding of a few validation cases as a diagnostic); teacher-forcing gap is softer but still there.

## 5. Input / output representation options

### 5a. STFT-only input, frame by frame
- Input: mixture STFT frames (log-magnitude + mixture phase, or real/imag) -> causal STFT encoder -> `m_t`.
- **Output = complex ratio mask on the mixture frame** (`S^_t = M_t * X_t`, then iSTFT), not frames generated from scratch: bounded by what is in the mixture, simple phase handling, soft errors.
- Feed back only a **compact summary** of `S^` (log-magnitude or pooled embedding), not the full complex STFT.
- **Two rates:** slow latent loop (every ~100-250 ms) carries evidence + prior; fast mask decoder (every STFT frame) is conditioned on the current slow latent.
- No tokens available, so latents must be **grounded** by a contrastive/reconstruction loss against the clean attended STFT plus a talker-identity term.

### 5b. Raw audio -> 50 Hz frames (current thinking)
- Mixture embedding at 50 Hz (20 ms per frame); 5 s window = **250 frames**.
- AM fuses mixture and EEG embeddings -> latents -> decoder -> speech. See section 6 for where the AR part sits.

### 5c. Discrete tokens (DAC) for the prior
Yes, the prior can run on DAC-style tokens, but at inference only STFT/raw audio is available, so DAC is used **only at training time** and a **student head** replaces it:

```
TRAINING ONLY (offline, precomputed once per stimulus)
  clean attended audio ─► DAC encoder ─► tokens c_t (codebook 1 [,2])    <- targets

INFERENCE
  mixture ─► causal enc ─► m_t ─┐
  EEG ─► e_(t+tau) ─────────────┤
                                ▼
          A. evidence head: logits p_AM(c_t | mix, eeg) ──┐
                                                          ├─ log-add ─► p(c_t)
  past estimated frames S^_<t ─► STFT->token head ─► c^_<t│
         (small causal student of DAC)         │          │
                                               ▼          │
          B. prior (token LM): p_prior(c_t | c^_<t, m_<=t) ┘
                                               ▼
        soft token embedding conditions the mask decoder  (output stays a mask)
```

- **STFT->token head:** small causal network trained on clean speech (and on *estimated* frames, to be robust) to predict the time-aligned DAC token. Never run DAC on the model's output (buffered lookahead, not differentiable through the quantizer).
- Evidence branch outputs logits over the **same vocabulary**, so the log-domain fusion is a properly normalised shallow fusion. This is the cleanest version of the probabilistic fusion.
- Keep the **output as a mask on the mixture**; tokens only condition it. Generating audio from tokens predicted from weak EEG evidence would make quality depend on every token.
- Use **codebook 1 (maybe 2)**: deeper residual codebooks are fine detail and hard for a prior.
- Feedback: use the **probability-weighted codebook embedding** (soft) or straight-through, not a hard argmax.
- Training data: stimuli are fixed files, so tokens are precomputed once. Apply the attended gain before tokenizing.
- Gain is still mostly acoustic continuity (codec tokens carry pitch/timbre, little language), but a discrete distribution is more peaked and easier to fuse.

**DAC frame rates (from memory, verify against the checkpoint config):**

| Model | Sample rate | Hop | Frame rate | Codebooks |
|---|---|---|---|---|
| 44 kHz | 44.1 kHz | 512 | ~86 Hz | 9 |
| 24 kHz | 24 kHz | 320 | 75 Hz | 32 |
| 16 kHz | 16 kHz | 320 | 50 Hz | 12 |

The dataset audio is 16 kHz (`audio_sr` in the map) and the mixture embedding is planned at 50 Hz, so the 16 kHz model (hop 320, 20 ms) lines up. Pick the STFT hop equal to the DAC hop (320) or a divisor (160, 80) so one token step maps to one or an integer number of STFT frames. That solves "one frame produces one latent unit".

## 6. Where the AR comes from with 5 s windows (block-AR)

Key insight: **inside a window the AM is parallel and bidirectional** (it sees all 250 mixture frames and the EEG), so frame-level AR inside the window adds little. The value is **carrying a latent context from one window to the next**: block-autoregressive, parallel within a window, autoregressive across windows.

```
 window k-1                         window k                      window k+1
 ┌────────────────────┐            ┌────────────────────┐
 │ mix m (250 @50Hz)  │            │ mix m (250 @50Hz)  │
 │ EEG e (+tau extra) │            │ EEG e (+tau extra) │
 │   ▼ AM (parallel)  │            │   ▼ AM (parallel)  │
 │  z^A_1..250        │   tail     │  z^A_1..250   ▲    │
 │   ▼ prior + fuse   │──────────► │   ▼ prior+fuse│    │──► ...
 │  z_1..250 ─► dec ─► speech      │  z_1..250 ─► dec ─► speech
 └────────────────────┘ (last N    └────────────────────┘
                         latents)        prefix context
```

1. **Within a window:** AM gives all 250 latents at once. Optional frame-level AR inside the window = a causal-masked transformer over `z` (parallel in training with teacher forcing, 250 sequential steps at inference); small gain unless the decoder is generative.
2. **Across windows:** window `k` is conditioned on the tail of window `k-1` (last N fused latents, e.g. 1-2 s = 50-100 frames), cross-attended by the prior branch. Those latents already encode the earlier decision ("keep following this voice"). This fixes window-level **talker flips** (per-window accuracy is only about 68 %). It is the learned-latent version of the sticky HMM.
3. **EEG lag (~100-300 ms, tau):** EEG at time t reflects audio from earlier, so decoding frame t needs EEG up to t+tau. Give the EEG a window extending **tau past** the audio window, or use overlapping windows and keep the centre of each output. First frames of a window profit from the prefix in the same way.
4. **Rate mismatch** (EEG 64 Hz vs audio frames at 50-100 Hz): easiest is cross-attention from the slow loop over EEG latents instead of a one-to-one alignment.
5. **Latency:** output lags input by at least one window (5 s) plus tau. Fine offline; a real cost for live use. Shorter chunks cut latency but give the EEG less evidence per chunk.

## 7. What a training batch looks like

A **window = one training sample**: 5 s of mixture + matching EEG + clean target, plus a short history from earlier in the *same* recording. Batch rows are independent (no cross-sample dependency, so shuffling, DDP and the current `BalancedSampler` still work).

### Option (b) — window + history prefix (start here)
Each row is cut as `[ L s history | 5 s window ]` (L ~ 2 s) plus tau of extra EEG at the end:

| Tensor | Shape | Note |
|---|---|---|
| EEG | (B, 64, (L+5+tau)*64) | one recording per row |
| mixture audio | (B, (L+5)*16000) | embedded to (B, (L+5)*50, d) |
| target attended audio | (B, (L+5)*16000) | latents / tokens of this = training targets |
| subject id, direction, has_partner | (B,) | as now |

```
 row 1: subject A, trial 2   [──L──|────5 s────]
 row 2: subject D, trial 6   [──L──|────5 s────]
 row 3: Sparr 046, podcast   [──L──|────5 s────]      (different recordings, subjects, times)
```

- Loss on the last 5 s (250 frames); history frames are context only (or small weight).
- Prefix in training = latents of the **clean target** history via the encoder (teacher forcing).
- **Prefix dropout** (empty/learned-start prefix on some rows) covers the first window of a recording at inference.
- Weakness: the prefix is always clean in training, but is the model's own (with errors) at inference = exposure-bias gap.

### Option (a) — chains of windows (second stage, scheduled sampling)
A row is K consecutive 5 s windows (e.g. K=3 = 15 s), shape (B, K, ...). Loop over chunks; chunk k's prefix = previous chunk's output. Early training: clean-target prefix; later: the model's own. Carried latents either detached between chunks (cheap) or with gradient (costly). Slower and heavier per row.

### Pairs in the batch
KUL **swap pairs** (trial i and i+4: same mixture, opposite attended talker) should be in the batch together, so the true `p(att | mix)` is 50/50 across the pair and the prior cannot learn shortcuts ("louder talker", "left channel"). The current C2 task already assembles such pairs.

### Inference
Sequential over a long recording; window 1 has no prefix, window k uses the tail of window k-1.

## 8. Training recipe

- **Losses:** `L_fused + alpha * L_evidence-only + beta * L_prior-only (+ swap-pair check)`, so neither branch absorbs the other's job (internal-LM style).
- **Ground the latents** (otherwise drift/collapse): contrastive/reconstruction loss of `z_t` against the attended-audio embedding (the existing contrastive embeddings help), plus a talker contrastive/classification term on the talker part. With tokens: cross-entropy on codebook 1 (and 2).
- **Exposure bias:** teacher forcing early, scheduled sampling later (option (a) stage); keep the EEG branch able to **override** the prior.
- **Output loss:** STFT-domain loss on `S^` (magnitude + complex terms) if the output is a mask.

## 9. Evaluation and tests

- **Swap-pair test (the key one):** prior-only branch should score ~**50 %** on swap pairs; the fused model should **flip with the EEG**. Prior-only above 50 % means it uses a shortcut (loudness, channel).
- Compare fused vs evidence-only on the same val/test windows: separation quality and attended-talker accuracy (per window, and for chains across windows).
- Compare against the **sticky HMM / smoother baseline** (section 10): if it captures most of the gain, the learned prior may not be worth the complexity.
- Use the existing swap-timecourse tooling (`misc/plot_swap_timecourse.py`, `misc/replot_swap_timecourse.py`) with fused vs evidence-only latents.

## 10. Cheap baseline to run first

Treat `gap = cos(e, a1) - cos(e, a2)` per frame/window as the emission and run a two-state **sticky HMM** (stay prob ~0.99) or a **causal exponential smoother**; calibrate the temperature on val (gap mean ~0.04, std ~0.085 per 5 s window). No retraining. Can be tested right now on the cached `curves_*.npz` in `runs/joint_KUL_SPARR_encoder_7_(4-2)/swap_timecourse_epoch_005`. Compare with the 5 s / 10 s numbers in section 1.

## 11. Risks

- **Lock-in:** a wrong early choice carried forward (main thing to test).
- **No fix for bad subjects:** S01-like subjects just get a more stable wrong answer.
- **Too sticky = lags real attention switches.** KUL has a fixed attended talker per trial, which flatters the method and hides this cost.
- **Latent collapse** without grounding; latents hard to inspect.
- **Student-head errors** (STFT->token) enter the prior; train it on estimated/noisy frames too.
- Latency and error accumulation from the feedback loop; long AR chains over STFT frames are slow/unstable, which is why the loop runs at a slow rate or across windows.
- Generative output from tokens makes quality depend on every token; prefer a mask on the mixture.

## 12. Open questions / decisions

- Which representation does the extraction (TSE) stage predict: waveform, wav2vec embeddings, or codec tokens? (the prior should work in a token/embedding space; waveform would need an added unit/embedding target)
- Prior on continuous latents or on DAC codebook-1 tokens?
- History length **L** (guess 1-2 s), chain length **K** for option (a), EEG extension **tau**, decoder type (mask on mixture vs generative).
- Frame rate / hop alignment: 50 Hz with hop 320 at 16 kHz (DAC 16 kHz model).
- Is the AAD loss (`w_c3`) on in the current run? (a direct attended > interferer loss might already widen the gap relative to the noise)

## 13. Next steps

1. Sticky-HMM / smoother baseline on the cached cosine curves (section 10).
2. If it shows a gain: prototype the latent continuity branch with option (b) batches and the swap-pair test.
3. Then add scheduled sampling with option (a) chains; consider the DAC-token variant for a properly normalised fusion.
