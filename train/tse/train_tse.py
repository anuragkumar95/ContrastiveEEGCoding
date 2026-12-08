"""
Entry point of the TSE stage: train the EEG-conditioned target-speaker extractor (arch TRACE: model/TRACE/tse_model.EEGTSE, or the baseline arch neurospex: model/neurospex) with an SI-SDR based objective.

  python train/tse/train_tse.py --config config/Stage2-TSE/config_tse.yaml [section.key=value ...]
  torchrun --standalone --nproc_per_node=<n> train/tse/train_tse.py --config config/Stage2-TSE/config_tse.yaml     (data.batch_size is per GPU)

Re-running the same command resumes from <train.out_dir>/last.pt. The loss modes, logged metrics and checkpoints are described in tse_trainer.py;
helpers are in tse_utils.py, the settings in tse_config.py.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "train", "contrastive"), os.path.join(ROOT, "eval", "tse", "TRACE")]   # repo root (Data, model), config, eval_tse

from tse_config import TSEConfig
from tse_trainer import TSETrainer


def main():
    """Parse the command line, build the config and train."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/Stage2-TSE/config_tse.yaml")
    ap.add_argument("overrides", nargs="*", help="section.key=value (YAML values), e.g. optim.lr=3e-4 enc_ckpt=runs/x/best.pt")
    a = ap.parse_args()
    TSETrainer(TSEConfig.from_yaml(a.config, a.overrides)).train()


if __name__ == "__main__":
    main()
