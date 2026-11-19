# encoding: utf-8
"""HOW TO: predict mRNA degradation (in-cell) with the combined mRNA-FMs backbone.

    data   : a full mRNA as a multi-stream token dict -- RNA-FM reads the 5'UTR and
             3'UTR, CDS-FM reads the CDS, and the streams assemble into an mRNA-level
             representation (+ an amask / one-hot the head uses)
    model  : build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")
    output : a real-valued degradation score `r-deg-cell`
    extra  : CTL attribution + attention weight over the full-mRNA positions

Run:  PYTHONPATH=<repo-root> python mRNA-Degradation-Cell_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

# 1. MODEL -- the combined mRNA-FMs backbone (auto-assembles RNA-FM + CDS-FM) + head.
model, alphabet = build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")

# 2. DATA -- a full mRNA, tokenised as one stream per region (5'UTR / CDS / 3'UTR / mRNA).
ex = load_example("mRNA-Degradation-Cell_CombOpt.pt")
print(f"input mRNA : {ex['name']}")
print(f"  token streams:")
for k, v in ex["token"].items():
    print(f"     {k:22s} {tuple(v.shape)}")

# 3. OUTPUT (+ interpretation).
inputs = build_inputs(ex)
pred, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)

print(f"\npredicted degradation (r-deg-cell): {pred:+.4f}")
print(f"top mRNA positions by |attribution|: {show_top_positions(attribution)}")
