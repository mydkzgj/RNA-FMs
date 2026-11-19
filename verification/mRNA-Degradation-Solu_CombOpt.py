# encoding: utf-8
"""mRNA-FMs mRNA-Degradation (Solu) -- self-contained demo/check.

Builds `build_model("mrna-fm", heads="mRNA-Deg-Solu-Predictor")` (COMBINED mRNA-FMs backbone + seq-like ctl
ensemble head) from the HF repo and, for a few committed samples
(data/verification/Deg-Solu.pt), checks it reproduces the ORIGINAL ESM-GeneralSeq
trainval results:
  * forward PREDICTION (r-deg-solu)                  vs work_space pd_trainval.csv
  * CTL attention weight                             vs attenweight_trainval.csv
  * CTL attribution (per-position, grad-based)       vs attribution_trainval.csv

  PYTHONPATH=<repo-root> python mRNA-Degradation-Solu_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["deg-solu"]["golden"])
