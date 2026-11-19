# encoding: utf-8
"""mRNA-FMs mRNA-Degradation (Cell) -- self-contained demo/check.

Builds `build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")` (the COMBINED mRNA-FMs backbone -- RNA-FM over
5'/3'UTR + CDS-FM over CDS -> 2560 -- plus a seq-like ctl ensemble head) from the HF
repo and, for a few committed samples (data/verification/Deg-Cell.pt), checks it
reproduces the ORIGINAL ESM-GeneralSeq trainval results:
  * forward PREDICTION (r-deg-cell)                  vs work_space pd_trainval.csv
  * CTL attention weight                             vs attenweight_trainval.csv
  * CTL attribution (per-position, grad-based)       vs attribution_trainval.csv

The combined-backbone token dict rides inside the golden and is fed as-is.

  PYTHONPATH=<repo-root> python mRNA-Degradation-Cell_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["deg-cell"]["golden"])
