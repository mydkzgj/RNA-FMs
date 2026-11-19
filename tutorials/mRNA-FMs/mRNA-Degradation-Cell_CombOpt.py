# encoding: utf-8
"""HOW TO: predict mRNA degradation (in-cell) with the combined mRNA-FMs backbone.

    data   : a full mRNA as 5'UTR / CDS / 3'UTR (from examples/*.csv) -> four token streams
    model  : build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")
    output : a real-valued degradation score `r-deg-cell`
    extra  : CTL attribution + attention weight over the full-mRNA positions

The combined backbone reads four streams: RNA-FM over the 5'UTR and 3'UTR (nucleotides),
CDS-FM over the CDS (codons), and a per-nucleotide region track (5'UTR / CDS / 3'UTR).

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Degradation-Cell_CombOpt.py
"""
import csv
import os
import torch
from rnafm.models import build_model
from rnafm.models.utils import interpret_ctl, plot_interpretability

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")


def build_streams(alphabet_dict, utr5, cds, utr3):
    """5'UTR / CDS / 3'UTR strings -> the four token streams the combined backbone reads."""
    rna, cd, mr = alphabet_dict["RNA-FM"], alphabet_dict["CDS-FM"], alphabet_dict["mRNA"]
    tok = lambda x: torch.tensor([x], dtype=torch.int64)
    return {
        "RNA-FM:r-seq#5utr": tok([rna.cls_idx] + [rna.get_idx(c) for c in utr5] + [rna.eos_idx]),
        "RNA-FM:r-seq#3utr": tok([rna.cls_idx] + [rna.get_idx(c) for c in utr3] + [rna.eos_idx]),
        "CDS-FM:r-seq#cds":  tok([cd.cls_idx] + [cd.get_idx(cds[i * 3:i * 3 + 3]) for i in range(len(cds) // 3)]),
        "mRNA:r-seq#mrna":   tok([mr.cls_idx] + [mr.get_idx("U")] * len(utr5)
                                 + [mr.get_idx("G")] * len(cds) + [mr.get_idx("C")] * len(utr3)),
    }


# 1. MODEL -- the combined mRNA-FMs backbone (auto-assembles RNA-FM + CDS-FM) + head.
model, alphabet = build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")

# 2. DATA -- 5'UTR / CDS / 3'UTR from the CSV -> the four token streams.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Degradation-Cell_CombOpt.csv")) as f:
    row = next(csv.DictReader(f))
name, u5, cds, u3 = row["name"], row["5utr"], row["cds"], row["3utr"]
token = build_streams(model.backbone.alphabet_dict, u5, cds, u3)
inputs = {"description": [name], "token": token}
cds_bounds = (len(u5), len(u5) + len(cds))
print(f"input mRNA : {name}  (5'UTR {len(u5)} / CDS {len(cds)} / 3'UTR {len(u3)} nt)")
for k, v in token.items():
    print(f"     {k:22s} {tuple(v.shape)}")

# 3. OUTPUT (+ interpretation).
pred, attenweight, attribution, extra = interpret_ctl(model, "r-deg-cell", inputs)
top = [(i, round(attribution[i].item(), 4)) for i in sorted(attribution.abs().topk(5).indices.tolist())]
print(f"\npredicted degradation (r-deg-cell): {pred:+.4f}")
print(f"top mRNA positions by |attribution|: {top}")

# 4. VISUALISE -- attribution summed per region (5'UTR / CDS / 3'UTR)
png = plot_interpretability(attribution, attenweight, aggregation="region",
                            name="Deg-Cell", cds_bounds=cds_bounds)
print(f"saved per-region interpretability plot -> {png}")
