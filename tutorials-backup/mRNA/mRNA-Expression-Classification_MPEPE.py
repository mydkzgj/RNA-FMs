# encoding: utf-8
"""HOW TO: classify a coding sequence as high/low expression with CDS-FM.

    data   : a coding sequence (MPEPE panel), codon-tokenised for CDS-FM
    model  : build_model("cds-fm", heads="mRNA-Expression-Classifier")
    output : a logit `pe-cls` -> sigmoid -> probability of high expression
    extra  : CTL attribution + attention weight -> which codons matter

Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Classification_MPEPE.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

# 1. MODEL -- CDS-FM backbone + the expression-classification head.
model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Classifier")

# 2. DATA -- one example coding sequence, already codon-tokenised for CDS-FM.
ex = load_example("mRNA-Expression-Classification_MPEPE.pt")
print(f"input mRNA : {ex['name']}")
print(f"  sequence : {ex['sequence'][:60]}...  ({len(ex['sequence'])} nt)")
print(f"  tokens   : {tuple(ex['token'].shape)}  (cls + {ex['token'].shape[1]-2} codons + eos)")

# 3. OUTPUT -- classifier emits a logit; sigmoid turns it into a probability.
inputs = build_inputs(ex)
logit, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)
prob = torch.sigmoid(torch.tensor(logit)).item()

print(f"\nlogit (pe-cls): {logit:+.4f}  ->  P(high expression) = {prob:.3f}")
print(f"top codons by |attribution|: {show_top_positions(attribution)}")
