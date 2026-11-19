# encoding: utf-8
"""CDS-FM mRNA-Expression Classification (MPEPE) -- self-contained demo/check.

Builds `build_model("cds-fm", heads="mRNA-Expression-Classifier")` (CDS-FM + seq-like ctl ensemble head)
from the HF repo and, for a few committed samples (data/verification/MPEPE.pt),
checks it reproduces the ORIGINAL ESM-GeneralSeq results on the Laccase-13B22 set:
  * forward PREDICTION (pe-cls, sigmoid)             vs work_space pd_Laccase-13B22.csv
  * CTL attention weight                             vs attenweight_Laccase-13B22.csv
  * CTL attribution (per-position, grad-based)       vs attribute_Laccase-13B22.csv

  PYTHONPATH=<repo-root> python mRNA-Expression-Classification_MPEPE.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _verify import run
from _tasks import TASKS

if __name__ == "__main__":
    run(TASKS["classifier"]["golden"])
