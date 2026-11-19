# encoding: utf-8
"""HOW TO: predict ribosome load (in-cell) with the combined mRNA-FMs backbone.

Same shape as the degradation demos (full-mRNA multi-stream input, combined backbone),
just a different head / target.

    model  : build_model("mrna-fm", heads="mRNA-RBL-Cell-Predictor")
    output : a real-valued ribosome-load score `r-rbl-cell`

Run:  PYTHONPATH=<repo-root> python mRNA-RibosomeLoad-Cell_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

model, alphabet = build_model("mrna-fm", heads="mRNA-RBL-Cell-Predictor")

ex = load_example("mRNA-RibosomeLoad-Cell_CombOpt.pt")
print(f"input mRNA : {ex['name']}  (streams: {', '.join(ex['token'])})")

inputs = build_inputs(ex)
pred, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)

print(f"predicted ribosome load (r-rbl-cell): {pred:+.4f}")
print(f"top mRNA positions by |attribution|: {show_top_positions(attribution)}")
