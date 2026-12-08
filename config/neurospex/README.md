# NeuroSpex baseline

Config of the NeuroSpex baseline (arXiv:2409.02489), trained with the same `TSETrainer` as TRACE (`arch: neurospex`):

```bash
python train/tse/train_tse.py --config config/neurospex/config_KUL_eeg_neurospex_2spk_paper.yaml [section.key=value ...]
python eval/tse/neurospex/eval_neurospex.py --ckpt runs/neurospex_KUL_64hz/best.pt     # EEG controls: real / zeros / noise / unpaired
```

- Model code: `model/neurospex/`. Architecture settings are typed fields of the `neurospex:` section (`NeuroSpexCfg`) (override one with `neurospex.n_ca_blocks=2`).
- Data: the same trial map, splits and 64 Hz KUL EEG as TRACE; only the raw 8 kHz waveform is used as audio (`data.audio_sr: 8000`).
- Trained from scratch: no `enc_ckpt`. The mixture settings (SNR, RMS, EEG normalisation) are in `data.overrides`, set to those of the TRACE encoder run.
- Loss: `train.loss: sisdr` only (no STFT, pair head or attention maps).
