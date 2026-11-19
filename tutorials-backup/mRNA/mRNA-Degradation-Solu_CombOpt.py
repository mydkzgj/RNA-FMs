# encoding: utf-8
"""HOW TO: predict mRNA degradation (in-solution) with the combined mRNA-FMs backbone.

Same shape as mRNA-Degradation-Cell (full-mRNA multi-stream input, combined backbone),
just a different head / target.

    model  : build_model("mrna-fm", heads="mRNA-Deg-Solu-Predictor")
    output : a real-valued degradation score `r-deg-solu`

Run:  PYTHONPATH=<repo-root> python mRNA-Degradation-Solu_CombOpt.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rnafm.models import build_model
from _common import load_example, build_inputs, interpret_ctl, show_top_positions

model, alphabet = build_model("mrna-fm", heads="mRNA-Deg-Solu-Predictor")

ex = load_example("mRNA-Degradation-Solu_CombOpt.pt")
print(f"input mRNA : {ex['name']}  (streams: {', '.join(ex['token'])})")

inputs = build_inputs(ex)
pred, attenweight, attribution = interpret_ctl(model, ex["target"], inputs)

print(f"predicted degradation (r-deg-solu): {pred:+.4f}")
print(f"top mRNA positions by |attribution|: {show_top_positions(attribution)}")
