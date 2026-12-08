"""
Entry point of the contrastive stage (single process or multi-GPU). Re-running the same command resumes from <train.out_dir>/last.pt.

  python train/contrastive/train_contrastive.py --config config/Stage1-Contrastive/config_contrastive_joint.yaml [section.key=value ...]
  torchrun --standalone --nproc_per_node=4 train/contrastive/train_contrastive.py --config config/Stage1-Contrastive/config_contrastive_joint.yaml train.out_dir=runs/exp1
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)                                  # repo root: Data, model

from config import Config
from trainer import Trainer


def str2bool(v):
    """Parse a True / False command-line value.
    ARGS
       v : text such as true, 1, yes, false, 0, no, str
    Returns
       The parsed value, bool
    """
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected True/False, got {v!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/Stage1-Contrastive/config_contrastive_joint.yaml")
    ap.add_argument("overrides", nargs="*", help="section.key=value, e.g. optim.lr=3e-4")
    ap.add_argument("--add_direction_classification", type=str2bool, default=None, metavar="True/False",
                    help="auxiliary attended-side (L/R) classifier; default: the config value")
    a = ap.parse_args()
    cfg = Config.from_yaml(a.config, a.overrides)
    if a.add_direction_classification is not None:
        cfg.model.add_direction_classification = a.add_direction_classification
    Trainer(cfg).train()
