# encoding: utf-8
"""CDS-FM mRNA-Expression Regression (mRFP) -- self-contained demo/check.

Builds the RNA-FMs model `build_model("cds-fm", heads="mRNA-Expression-Regressor")` (CDS-FM + seq-like ctl
ensemble head) from the HF repo and, for a few committed samples
(data/verification/mRFP.pt), checks it reproduces the ORIGINAL ESM-GeneralSeq
results byte-for-byte-ish:
  * forward PREDICTION (r-seq -> pe)                vs work_space pd_test.csv
  * CTL attention weight  (cls-query attention)     vs attenweight_test.csv
  * CTL attribution       (per-position, grad-based) vs attribute_test.csv

  PYTHONPATH=<repo-root> python mRNA-Expression-Regression_mRFP.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["regressor"]["golden"])
