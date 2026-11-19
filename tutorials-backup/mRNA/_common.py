# encoding: utf-8
"""Shared helpers for the mRNA how-to demos.

Every mRNA task is built the same way -- ``build_model("<zoo>", heads="<Arch>")`` --
and run the same way. The CTL (compact-attention) seq-like heads additionally expose
two interpretability signals; the mechanics are identical across tasks, so they live
here and each task script stays focused on *what the task is*.

CDS-FM tokenises coding sequences at the **codon (3-mer)** level and the combined
mRNA-FMs backbone consumes a **multi-stream token dict** (5'UTR / CDS / 3'UTR / mRNA)
plus sample-level features -- all produced by the data pipeline. So instead of
re-implementing that pipeline, these demos ship one real, already-tokenised example
per task under ``data/examples/`` and show how to *run and interpret* the model on it.
(For raw-sequence-in tasks where tokenisation is trivial -- RNA secondary structure,
protein contact -- see ``../RNA/`` and ``../protein/``, which tokenise from a string.)
"""
import os
import torch

EXAMPLE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "examples")
)


def load_example(filename):
    """Load a committed example input (one real mRNA): its id/sequence and the
    model-ready, already-tokenised ``token`` (+ any sample-level ``extra`` features)."""
    return torch.load(os.path.join(EXAMPLE_DIR, filename), weights_only=False)


def build_inputs(ex):
    """Assemble the forward-input dict: description + token (+ any extra features the
    head consumes, e.g. iCodon's species / cell-type / length descriptors)."""
    return {"description": [ex["name"]], "token": ex["token"], **ex.get("extra", {})}


def predict(model, target, inputs):
    """Run the model and return the scalar prediction for ``target``."""
    model.eval()
    with torch.no_grad():
        out = model(inputs)
    return out[target].flatten()[0].item()


def interpret_ctl(model, target, inputs):
    """Predict AND explain, for the CTL seq-like heads. Returns
    ``(prediction, attenweight, attribution)`` where the latter two are 1-D
    per-position tensors:

      * ``attenweight``  -- the cls-query attention over positions (mean over heads,
        mean over ensemble folds): where the head *looks*.
      * ``attribution``  -- gradient x value attribution per position (summed over
        folds): how much each position *pushes* the score. ``sum ≈ prediction``.
    """
    model.eval()
    model.backbone_frozen = 0                         # let gradients reach the head
    for name, mod in model.named_modules():           # arm attribution on each fold's projection
        if name.startswith("downstream_modules.seq-like_ctl") and name.endswith(".pre_proj"):
            mod.init_attribution()
    key = next(k for k in model.downstream_modules if target in k and "ctl" in k)
    head = model.downstream_modules[key]

    out = model(inputs)                               # forward WITH grad enabled
    prediction = out[target].flatten()[0].item()
    attenweight = out[f"{target}/attenweight"][0].mean(dim=0)[0].detach()
    ret = head.do_attribution(out[target], None, extra_inputs=[], verbose=False)
    attribution = (ret[0] if isinstance(ret, tuple) else ret)[0].detach()
    return prediction, attenweight, attribution


def show_top_positions(attribution, k=5):
    """Pretty-print the k most influential positions (by |attribution|)."""
    idx = attribution.abs().topk(min(k, attribution.numel())).indices.tolist()
    return [(i, round(attribution[i].item(), 4)) for i in sorted(idx)]
