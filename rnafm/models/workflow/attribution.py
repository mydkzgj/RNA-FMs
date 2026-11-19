# encoding: utf-8
"""Attribution -- the second step of the CTL loop
(prediction -> **attribution** -> optimization).

The CTL heads do not only score a sequence, they also say *where* they are looking. Three
helpers read that out; the convenient form is the model's own method::

    model, _ = build_model("cds-fm", heads="mRNA-Expression-Regressor")
    prediction, attenweight, attribution, extra = model.attribute(cds)

  * ``interpret_ctl(model, target, inputs)`` -- run a built model and extract the two
    interpretability signals: per-position ``attribution`` (gradient x value) and
    ``attenweight`` (cls-query attention), plus per-feature ``extra`` attribution when the
    head consumes sample-level features (iCodon). Needs a **forward and a backward** pass.
  * ``position_weights(model, target, tokens)`` -- the attention weight alone, from a
    forward pass only. Cheap, which is why the search in :mod:`.optimization` uses this
    one every round rather than ``interpret_ctl``.
  * ``plot_interpretability(attribution, attenweight, *, aggregation, ...)`` -- visualise
    them with a task-appropriate aggregation (``position`` / ``region`` / ``feature``).

``matplotlib`` is imported lazily inside ``plot_interpretability`` so ``import rnafm`` stays
free of a plotting dependency.
"""
import numpy as np

from .prediction import score_sequences

__all__ = ["interpret_ctl", "position_weights", "plot_interpretability"]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def interpret_ctl(model, target, inputs):
    """Predict AND explain, for the CTL seq-like heads. Returns
    ``(prediction, attenweight, attribution, extra)``:

      * ``attenweight`` -- 1-D, the cls-query attention over positions (mean over heads,
        mean over ensemble folds): where the head *looks*.
      * ``attribution`` -- 1-D, gradient x value attribution per position (summed over
        folds): how much each position *pushes* the score. ``sum ≈ prediction``.
      * ``extra`` -- ``None`` unless the head consumes sample-level features (iCodon:
        species / cell-type / ...). Then ``{"names": [...], "values": tensor}`` giving each
        feature's own attribution -- its share of the cls-position contribution
        (``attribution[0] ≈ sum(extra values)``).
    """
    model.eval()
    model.backbone_frozen = 0                          # let gradients reach the head

    # sample-level extra features must be grad-able leaf tensors to get their own
    # attribution. token/description and the combined backbone's one-hot/amask are not
    # features -> excluded (mirrors ESM-GeneralSeq's analyzer).
    exclude = {"description", "token", "one-hot", "amask"}
    extra_names, extra_inputs = [], []
    for k, v in inputs.items():
        if k not in exclude and hasattr(v, "is_floating_point") and v.is_floating_point():
            extra_inputs.append(v.requires_grad_(True))
            extra_names.append(k)

    for name, mod in model.named_modules():            # arm attribution on each fold's projection
        if name.startswith("downstream_modules.seq-like_ctl") and name.endswith(".pre_proj"):
            mod.init_attribution()
    key = next(k for k in model.downstream_modules if target in k and "ctl" in k)
    head = model.downstream_modules[key]

    out = model(inputs)                                # forward WITH grad enabled
    prediction = out[target].flatten()[0].item()
    attenweight = out[f"{target}/attenweight"][0].mean(dim=0)[0].detach()
    ret = head.do_attribution(out[target], None, extra_inputs=extra_inputs, verbose=False)
    attribution = (ret[0] if isinstance(ret, tuple) else ret)[0].detach()
    extra = None
    if isinstance(ret, tuple) and ret[1] is not None:
        extra = {"names": extra_names, "values": ret[1][0].detach()}
    return prediction, attenweight, attribution, extra


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=float)


def _aggregate(attribution, attenweight, aggregation, cds_bounds, extra):
    """Return (labels, attribution_values, attenweight_values_or_None, xlabel, kind).
    Nothing is dropped -- cls (and eos for ``position``) are kept, so the bars sum to the
    prediction (attribution) / to 1 (attention weight)."""
    attr, aw = _to_np(attribution), _to_np(attenweight)

    if aggregation == "position":
        # cls (v[0]) + per-base sequence (codons v[1:-1] spread over their 3 bases) + eos (v[-1])
        expand = lambda v: np.concatenate([[v[0]], np.repeat(v[1:-1] / 3.0, 3), [v[-1]]])
        a, w = expand(attr), expand(aw)
        return np.arange(len(a)), a, w, "cls · bases · eos", "track"

    if aggregation == "region":
        assert cds_bounds is not None, "region aggregation needs `cds_bounds=(start, end)`"
        s, e = cds_bounds                              # attr[0]=cls, attr[1:]=positions
        by = lambda v: np.array([v[0], v[1:s + 1].sum(), v[s + 1:e + 1].sum(), v[e + 1:].sum()])
        return ["cls", "5'UTR", "CDS", "3'UTR"], by(attr), by(aw), "region", "bar"

    if aggregation == "feature":
        assert extra is not None, "feature aggregation needs `extra` from interpret_ctl"
        labels = list(extra["names"]) + ["seq"]        # each feature, then the sequence
        vals = np.concatenate([_to_np(extra["values"]).ravel(), [attr[1:].sum()]])
        return labels, vals, None, "input component", "bar"  # no per-feature attention weight

    raise ValueError(f"unknown aggregation {aggregation!r} (use position / region / feature)")


def plot_interpretability(attribution, attenweight, *, aggregation, name="sample",
                          cds_bounds=None, extra=None, save_path=None):
    """Plot attribution (+ attention weight, where it decomposes) under the chosen
    aggregation. Returns the saved PNG path.

      * ``"position"`` -> per-base track (mRFP, MPEPE)
      * ``"region"``   -> 5'UTR / CDS / 3'UTR bars (deg, rbl; needs ``cds_bounds``)
      * ``"feature"``  -> per-input-component bars, sequence + sample features (iCodon;
                          needs ``extra``; attention weight is not per-feature so only
                          attribution is shown)
    """
    import matplotlib
    matplotlib.use("Agg")            # headless: save to file, no display needed
    import matplotlib.pyplot as plt

    labels, a, w, xlabel, kind = _aggregate(attribution, attenweight, aggregation, cds_bounds, extra)
    save_path = save_path or f"{name}_{aggregation}.png"

    panels = [("attribution", a, "#C44E52")]
    if w is not None:
        panels.append(("attention weight", w, "#4C72B0"))

    width = 9 if kind == "track" else max(4, 0.5 * len(labels))
    fig, axes = plt.subplots(len(panels), 1, figsize=(width, 2.6 * len(panels)),
                             sharex=(kind == "track"), squeeze=False)
    for ax, (title, vals, color) in zip(axes[:, 0], panels):
        if kind == "track":
            ax.fill_between(labels, vals, color=color, alpha=0.75, lw=0)
        else:
            ax.bar(range(len(labels)), vals, color=color)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45 if aggregation == "feature" else 0,
                               ha="right" if aggregation == "feature" else "center", fontsize=9)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel(title)
    axes[-1, 0].set_xlabel(xlabel)
    fig.suptitle(f"{name}  ·  {aggregation} aggregation")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Attention weight only (the cheap signal the search runs on)
# ---------------------------------------------------------------------------
def position_weights(model, target, tokens, **kw):
    """CTL attention weight over positions for a single sequence: ``(L,)``.

    Forward pass only -- no gradient, so unlike :func:`interpret_ctl` this gives the
    attention weight but *not* the attribution. That is the trade the optimizer wants.
    """
    _, aw = score_sequences(model, target, tokens, with_attention=True, **kw)
    return aw[0]
