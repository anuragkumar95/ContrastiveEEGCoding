"""
Entry point. Single process or multi-GPU:

  python train_contrastive.py --config config/config_contrastive.yaml [section.key=value ...]
  torchrun --standalone --nproc_per_node=4 train_contrastive.py --config config/config_contrastive.yaml train.out_dir=runs/exp1

Re-running the same command resumes from <train.out_dir>/last.pt.
"""
import argparse

from config import Config
from trainer import Trainer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config_contrastive.yaml")
    ap.add_argument("overrides", nargs="*", help="section.key=value, e.g. optim.lr=3e-4")
    a = ap.parse_args()
    Trainer(Config.from_yaml(a.config, a.overrides)).train()
