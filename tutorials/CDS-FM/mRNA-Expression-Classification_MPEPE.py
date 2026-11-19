# encoding: utf-8
"""HOW TO: classify a coding sequence as high/low expression with CDS-FM.

    data   : a coding sequence (MPEPE panel), read from examples/*.csv
    model  : build_model("cds-fm", heads="mRNA-Expression-Classifier")
    output : a logit `pe-cls` -> sigmoid -> probability of high expression
    extra  : CTL attribution + attention weight -> which codons matter

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Classification_MPEPE.py
"""
import csv
import os
import torch
from rnafm.models import build_model
from rnafm.models.workflow.attribution import plot_interpretability

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

# 1. MODEL -- CDS-FM backbone + the expression-classification head.
model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Classifier")

# 2. DATA -- a coding sequence from the example CSV; `model.attribute` codon-tokenises it.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Expression-Classification_MPEPE.csv")) as f:
    row = next(csv.DictReader(f))
name, cds = row["name"], row["sequence"]
print(f"input mRNA : {name}  ({len(cds)} nt)")
print(f"  sequence : {cds[:60]}...")
print(f"  tokens   : 1 + {len(cds) // 3}  (<cls> + codons -- no <eos> in this alphabet)")

# 3. OUTPUT -- classifier emits a logit; sigmoid turns it into a probability.
logit, attenweight, attribution, extra = model.attribute(cds, name=name)
prob = torch.sigmoid(torch.tensor(logit)).item()
top = [(i, round(attribution[i].item(), 4)) for i in sorted(attribution.abs().topk(5).indices.tolist())]
print(f"\nlogit (pe-cls): {logit:+.4f}  ->  P(high expression) = {prob:.3f}")
print(f"top codons by |attribution|: {top}")

# 4. VISUALISE -- per-base track
png = plot_interpretability(attribution, attenweight, aggregation="position", name="MPEPE")
print(f"saved per-base interpretability plot -> {png}")
