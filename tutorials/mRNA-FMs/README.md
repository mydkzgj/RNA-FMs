# mRNA-FMs tutorials

mRNA-FMs is the **combined** backbone: RNA-FM reads the 5'UTR and 3'UTR, CDS-FM reads the
CDS, and the streams assemble into a full-mRNA representation. Heads attach with
`build_model("mrna-fms", heads=...)`.

| script | model | output | interpretability plot |
|---|---|---|---|
| `mRNA-Degradation-Cell_CombOpt.py`  | `build_model("mrna-fms", heads="mRNA-Deg-Cell-Predictor")` | `r-deg-cell`  | per-region bars |
| `mRNA-Degradation-Solu_CombOpt.py`  | `build_model("mrna-fms", heads="mRNA-Deg-Solu-Predictor")` | `r-deg-solu`  | per-region bars |
| `mRNA-RibosomeLoad-Cell_CombOpt.py` | `build_model("mrna-fms", heads="mRNA-RBL-Cell-Predictor")` | `r-rbl-cell`  | per-region bars |

```bash
PYTHONPATH=<repo-root> python tutorials/mRNA-FMs/mRNA-Degradation-Cell_CombOpt.py
```

Each demo reads a full mRNA's 5'UTR / CDS / 3'UTR from `examples/*.csv` and builds the four token streams on the fly — the combined backbone takes several streams, so these scripts hand `model.attribute(inputs)` a prebuilt input dict rather than a bare sequence (otherwise self-contained).

## Visualising interpretability (shared by CDS-FM + mRNA-FMs)

`rnafm.models.workflow.attribution.plot_interpretability(attribution, attenweight, *, aggregation, ...)`
picks the aggregation per task; **nothing is dropped, so the bars sum to the output**:

| `aggregation` | bars | used by |
|---|---|---|
| `"position"` | `cls`, per-base sequence (codon value spread over its 3 bases), `eos` | CDS-FM expression (mRFP, MPEPE) |
| `"region"`   | `cls`, 5'UTR, CDS, 3'UTR (needs `cds_bounds=(start,end)`) | mRNA-FMs deg / rbl |
| `"feature"`  | each sample-level feature (species / cell-type / ...) + `seq` (the sequence summed) | CDS-FM stability (iCodon) |

Σ(attribution bars) ≈ prediction, Σ(attention weight bars) = 1 (the small attribution
residual is the gradient×value method's own approximation). For `feature`, `cls` is
*itself* the sum of the per-feature attributions, so it is decomposed rather than shown
separately; `interpret_ctl` returns those as its 4th value `extra`. Needs `matplotlib`.
