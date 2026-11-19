# encoding: utf-8
"""mRNA-FMs Ribosome-Load (Cell) -- self-contained demo/check.

Builds `build_model("mrna-fm", heads="mRNA-RBL-Cell-Predictor")` (COMBINED mRNA-FMs backbone + seq-like ctl
ensemble head) from the HF repo and, for a few committed samples
(data/verification/RBL-Cell.pt), checks it reproduces the ORIGINAL ESM-GeneralSeq
trainval results:
  * forward PREDICTION (r-rbl-cell)                  vs work_space pd_trainval.csv
  * CTL attention weight                             vs attenweight_trainval.csv
  * CTL attribution (per-position, grad-based)       vs attribution_trainval.csv

  PYTHONPATH=<repo-root> python mRNA-RibosomeLoad-Cell_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["rbl-cell"]["golden"])
