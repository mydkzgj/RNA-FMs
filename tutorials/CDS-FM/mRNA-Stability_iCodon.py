# encoding: utf-8
"""HOW TO: predict mRNA stability (half-life) with CDS-FM.

    data   : a coding sequence + sample-level features (species, cell type, assay
             type, UTR/CDS log-lengths), read from examples/*.csv and fused at cls
    model  : build_model("cds-fm", heads="mRNA-Stability-Predictor")
    output : a real-valued stability score `r-mrs`
    extra  : CTL attribution + attention weight; the features get their own attribution

This head is a SINGLE model (not an ensemble) and, unlike the expression heads, it
consumes extra features alongside the tokens (built from the CSV columns below).

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Stability_iCodon.py
"""
import csv
import os
import torch
from rnafm.models import build_model
from rnafm.models.utils import interpret_ctl, plot_interpretability

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

# the head's categorical feature vocabularies (fixed order = one-hot index)
SPECIES = ["fish", "human", "mouse", "xenopus"]
CELL_TYPE = ["293t", "embryo mzt", "hela", "k562", "mES cells", "RPE"]
DATATYPE = ["aamanitin polya", "aamanitin ribo", "endogenous", "slam-seq"]


def onehot(value, vocab):
    t = torch.zeros(1, len(vocab))
    t[0, vocab.index(value)] = 1.0
    return t


# 1. MODEL -- CDS-FM backbone + the mRNA-stability head (ctl-m, single model).
model, alphabet = build_model("cds-fm", heads="mRNA-Stability-Predictor")

# 2. DATA -- CDS (codon tokens) + the sample-level features, both from the CSV. The
#    categorical features become one-hots; the two log-lengths are stored x10 in the CSV.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Stability_iCodon.csv")) as f:
    row = next(csv.DictReader(f))
name, cds = row["name"], row["sequence"]
_, _, token = alphabet.get_batch_converter()([(name, cds)], 3)
inputs = {
    "description": [name], "token": token,
    "species": onehot(row["species"], SPECIES),
    "cell_type": onehot(row["cell_type"], CELL_TYPE),
    "datatype": onehot(row["datatype"], DATATYPE),
    "utrlenlog": torch.tensor([[float(row["utrlenlog"]) / 10.0]]),
    "cdslenlog": torch.tensor([[float(row["cdslenlog"]) / 10.0]]),
}
print(f"input mRNA : {name}  ({len(cds)} nt, {len(cds) // 3} codons)")
print(f"  features : species={row['species']}  cell_type={row['cell_type']}  datatype={row['datatype']}")

# 3. OUTPUT (+ interpretation).
pred, attenweight, attribution, extra = interpret_ctl(model, "r-mrs", inputs)
top = [(i, round(attribution[i].item(), 4)) for i in sorted(attribution.abs().topk(5).indices.tolist())]
print(f"\npredicted stability (r-mrs): {pred:+.4f}")
print(f"top codons by |attribution|: {top}")

# 4. VISUALISE -- attribution of each input component: the sequence (summed) alongside the
# sample-level features (species / cell-type / ...), like the paper.
print("per-feature attribution:",
      {n: round(float(v), 4) for n, v in zip(extra["names"], extra["values"])})
png = plot_interpretability(attribution, attenweight, aggregation="feature", name="iCodon", extra=extra)
print(f"saved per-component interpretability plot -> {png}")
