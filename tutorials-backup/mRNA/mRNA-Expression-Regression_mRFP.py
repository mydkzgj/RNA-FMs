# encoding: utf-8
"""HOW TO: predict mRNA/protein expression from a coding sequence with CDS-FM,
and see which codons drive the prediction.

    data   : a coding sequence (here: an mRFP variant), codon-tokenised for CDS-FM
    model  : build_model("cds-fm", heads="mRNA-Expression-Regressor")
    output : a real-valued expression score `pe`
    extra  : CTL attribution + attention weight -> which codons matter

Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Regression_mRFP.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

# 1. MODEL -- CDS-FM backbone + the expression-regression head, from the HF repo.
model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Regressor")

# 2. DATA -- one example coding sequence, already codon-tokenised for CDS-FM.
ex = load_example("mRNA-Expression-Regression_mRFP.pt")
n_codons = ex["token"].shape[1] - 2                       # minus cls + eos
print(f"input mRNA : {ex['name']}")
print(f"  sequence : {ex['sequence'][:60]}...  ({len(ex['sequence'])} nt)")
print(f"  tokens   : {tuple(ex['token'].shape)}  (cls + {n_codons} codons + eos)")

# 3. OUTPUT (+ interpretation) -- prediction, attention weight, attribution.
inputs = build_inputs(ex)
pred, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)

print(f"\npredicted expression (pe): {pred:+.4f}")
print(f"attention weight : {tuple(attenweight.shape)}  (where the head looks)")
print(f"attribution      : {tuple(attribution.shape)}  (how much each codon pushes the score; sum≈pred)")
print(f"top codons by |attribution|: {show_top_positions(attribution)}")
