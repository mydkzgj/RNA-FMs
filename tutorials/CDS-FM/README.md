# CDS-FM tutorials

CDS-FM is the **coding-sequence** foundation model (codon / 3-mer tokenisation, 33 layers,
1280-d). Prediction heads attach with `build_model("cds-fm", heads=...)`; raw embeddings
come from `build_backbone("CDS-FM")`.

| script | model | output | interpretability plot |
|---|---|---|---|
| `mRNA-Expression-Regression_mRFP.py`      | `build_model("cds-fm", heads="mRNA-Expression-Regressor")`  | `pe` (expression score) | per-base track |
| `mRNA-Expression-Classification_MPEPE.py` | `build_model("cds-fm", heads="mRNA-Expression-Classifier")` | `pe-cls` → P(high)      | per-base track |
| `mRNA-Stability_iCodon.py`                | `build_model("cds-fm", heads="mRNA-Stability-Predictor")`   | `r-mrs` (stability)     | per-**component** bars (seq + sample features) |
| `mRNA-Expression-Optimization_MPEPE.py`   | `build_model("cds-fm", heads="mRNA-Expression-Ranker")`     | a **trajectory** of improving variants | trajectory curves (guided vs random) |
| `mRNA-Embedding-Extraction.py`            | `build_backbone("CDS-FM")`                                  | per-codon + pooled embeddings (1280-d) | — |

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Regression_mRFP.py
```

## Optimization (prediction → attribution → **optimization**)

`mRNA-Expression-Optimization_MPEPE.py` closes the CTL loop: instead of only scoring a
sequence, it uses the head's own attention weight to decide *where* to mutate, scores
every allowed replacement codon there, and keeps the best — called as
`model.optimize(seq, rounds=100)`, over `rnafm.models.workflow.optimization`.

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Optimization_MPEPE.py            # 10 rounds, quick
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Optimization_MPEPE.py --rounds 100   # the published setting
```

The scoring oracle is the 20-fold **ensemble ranker** (`heads="mRNA-Expression-Ranker"`),
which never saw Laccase-13B22 in training, so nothing is re-trained per target. Two knobs
carry the comparison: `guide="attention"` vs `"uniform"` (guided vs random position
choice) and `vocab="any"` vs `"synonymous"` (protein free to change vs held fixed; this
dataset is the heterologous setting, so the demo uses `"any"`). The example CSV also ships
the published 7-mutation and optimum variants, so the run prints predicted-vs-published
scores as a check.

The prediction demos load a real coding sequence per task from a readable `examples/*.csv`
and call `model.predict(cds)` / `model.attribute(cds)` — the method reads the codon
vocabulary off the alphabet, so you no longer pass `k_mer=3` by hand;
each script is otherwise self-contained. The CTL interpretability (attribution +
attention weight) is visualised via `plot_interpretability(..., aggregation=...)` — see
`../mRNA-FMs/README.md` / the top README for the aggregation modes.
