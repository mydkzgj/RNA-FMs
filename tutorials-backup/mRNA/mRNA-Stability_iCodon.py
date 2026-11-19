# encoding: utf-8
"""HOW TO: predict mRNA stability (half-life) with CDS-FM.

    data   : a coding sequence + sample-level features (species, cell type, assay
             type, UTR/CDS log-lengths), all fused at the cls position by the head
    model  : build_model("cds-fm", heads="mRNA-Stability-Predictor")
    output : a real-valued stability score `r-mrs`
    extra  : CTL attribution + attention weight -> which codons matter

This head is a SINGLE model (not an ensemble) and, unlike the expression heads, it
consumes extra features alongside the tokens -- see `ex["extra"]` below.

Run:  PYTHONPATH=<repo-root> python mRNA-Stability_iCodon.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

# 1. MODEL -- CDS-FM backbone + the mRNA-stability head (ctl-m, single model).
model, alphabet = build_model("cds-fm", heads="mRNA-Stability-Predictor")

# 2. DATA -- coding sequence (codon tokens) + sample-level extra features.
ex = load_example("mRNA-Stability_iCodon.pt")
print(f"input mRNA : {ex['name']}")
print(f"  tokens   : {tuple(ex['token'].shape)}  (cls + {ex['token'].shape[1]-2} codons + eos)")
print(f"  extra features (fused at cls):")
for k, v in ex["extra"].items():
    print(f"     {k:12s} {tuple(v.shape)}")

# 3. OUTPUT (+ interpretation).
inputs = build_inputs(ex)                                  # note: spreads the extra features in
pred, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)

print(f"\npredicted stability (r-mrs): {pred:+.4f}")
print(f"top codons by |attribution|: {show_top_positions(attribution)}")
