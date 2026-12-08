"""
Evaluate a NeuroSpex baseline checkpoint (config arch: neurospex) window by window, with the same EEG controls as TRACE (real / zeros / noise / unpaired):
a model that really uses the EEG must drop to chance on the controls. The evaluation itself is shared with TRACE (eval/tse/TRACE/eval_tse.py).

  python eval/tse/neurospex/eval_neurospex.py --ckpt runs/neurospex_KUL/best.pt [--splits val test] [--hop_s 5] [--out_dir DIR] [section.key=value ...]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(ROOT, "eval", "tse", "TRACE")]

import eval_tse                                               # also puts the repo root, train/tse and train/contrastive on sys.path


if __name__ == "__main__":
    eval_tse.main()
