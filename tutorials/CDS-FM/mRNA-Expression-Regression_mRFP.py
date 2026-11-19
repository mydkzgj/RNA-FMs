# encoding: utf-8
"""HOW TO: predict mRNA/protein expression from a coding sequence with CDS-FM,
and see which codons drive the prediction.

    data   : a coding sequence (here: an mRFP variant), read from examples/*.csv
    model  : build_model("cds-fm", heads="mRNA-Expression-Regressor")
    output : a real-valued expression score `pe`
    extra  : CTL attribution + attention weight -> which codons matter

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Regression_mRFP.py
"""
import csv
import os
from rnafm.models import build_model
from rnafm.models.utils import interpret_ctl, plot_interpretability

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

# 1. MODEL -- CDS-FM backbone + the expression-regression head, from the HF repo.
model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Regressor")

# 2. DATA -- a coding sequence from the example CSV. CDS-FM reads CODONS, so tokenise
#    with k_mer=3: <cls> + codons + <eos>.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Expression-Regression_mRFP.csv")) as f:
    row = next(csv.DictReader(f))
name, cds = row["name"], row["sequence"]
_, _, token = alphabet.get_batch_converter()([(name, cds)], 3)
inputs = {"description": [name], "token": token}
print(f"input mRNA : {name}  ({len(cds)} nt)")
print(f"  sequence : {cds[:60]}...")
print(f"  tokens   : {tuple(token.shape)}  (cls + {len(cds) // 3} codons + eos)")

# 3. OUTPUT (+ interpretation) -- prediction, attention weight, attribution.
pred, attenweight, attribution, extra = interpret_ctl(model, "pe", inputs)
top = [(i, round(attribution[i].item(), 4)) for i in sorted(attribution.abs().topk(5).indices.tolist())]
print(f"\npredicted expression (pe): {pred:+.4f}")
print(f"attention weight : {tuple(attenweight.shape)}  (where the head looks)")
print(f"attribution      : {tuple(attribution.shape)}  (how much each codon pushes the score; sum≈pred)")
print(f"top codons by |attribution|: {top}")

# 4. VISUALISE -- per-base track (each codon's value spread over its 3 bases)
png = plot_interpretability(attribution, attenweight, aggregation="position", name="mRFP")
print(f"saved per-base interpretability plot -> {png}")
