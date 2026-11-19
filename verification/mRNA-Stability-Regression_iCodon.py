# encoding: utf-8
"""CDS-FM mRNA-Stability Regression (iCodon) -- self-contained demo/check.

Builds `build_model("cds-fm", heads="mRNA-Stability-Predictor")` (CDS-FM + seq-like ctl-m SINGLE head with
sample-level extra features species/cell_type/datatype/utr&cds-len) from the HF
repo and, for a few committed samples (data/verification/iCodon.pt), checks it
reproduces the ORIGINAL ESM-GeneralSeq results on the test-protein-7263 set:
  * forward PREDICTION (r-mrs)                       vs work_space pd_test.csv
  * CTL attention weight                             vs attenweight_test-protein-7263.csv
  * CTL attribution (per-position, grad-based)       vs attribution_test-protein-7263.csv

The extra-feature tensors travel inside the committed golden and are fed into the
forward input dict automatically (see _verify.run).

  PYTHONPATH=<repo-root> python mRNA-Stability-Regression_iCodon.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["icodon"]["golden"])
