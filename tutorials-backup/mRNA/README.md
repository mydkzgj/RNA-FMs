# mRNA how-to demos

Predicting mRNA properties with CDS-FM (coding-sequence) and the combined mRNA-FMs
backbone (5'UTR + CDS + 3'UTR), plus CTL interpretability.

| script | model | output | interpretability |
|---|---|---|---|
| `mRNA-Expression-Regression_mRFP.py`      | `build_model("cds-fm", heads="mRNA-Expression-Regressor")`  | `pe` (expression score)   | ✓ attribution + attention |
| `mRNA-Expression-Classification_MPEPE.py` | `build_model("cds-fm", heads="mRNA-Expression-Classifier")` | `pe-cls` → P(high)        | ✓ |
| `mRNA-Stability_iCodon.py`                | `build_model("cds-fm", heads="mRNA-Stability-Predictor")`   | `r-mrs` (stability)       | ✓ (+ sample-level features) |
| `mRNA-Degradation-Cell_CombOpt.py`        | `build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")`   | `r-deg-cell`              | ✓ |
| `mRNA-Degradation-Solu_CombOpt.py`        | `build_model("mrna-fm", heads="mRNA-Deg-Solu-Predictor")`   | `r-deg-solu`              | ✓ |
| `mRNA-RibosomeLoad-Cell_CombOpt.py`       | `build_model("mrna-fm", heads="mRNA-RBL-Cell-Predictor")`   | `r-rbl-cell`              | ✓ |
| `mRNA-Embedding-Extraction.py`            | `build_backbone("CDS-FM")`                                  | per-codon + pooled embeddings (1280-d) | — |

> **Prediction vs representation:** `build_model(..., heads=...)` gives a task head's
> output; `build_backbone(...)` gives the raw backbone so you can read
> `out["representations"][layer]`. CDS-FM reads **codons**, so tokenise with `k_mer=3`:
> `alphabet.get_batch_converter()(data, 3)`.

```bash
PYTHONPATH=<repo-root> python tutorials/mRNA/mRNA-Expression-Regression_mRFP.py
```

## About the inputs

CDS-FM tokenises coding sequences at the **codon (3-mer)** level, and the combined
mRNA-FMs backbone takes a **multi-stream token dict** (5'UTR / CDS / 3'UTR / mRNA)
plus sample-level features — all produced by the data pipeline. So these demos ship
one real, already-tokenised example per task under `data/examples/` and focus on how
to **run and interpret** the model. `_common.py` holds the shared helpers
(`load_example`, `build_inputs`, `interpret_ctl`).

Two interpretability signals come out of every CTL head:

- **attention weight** — the cls-query attention over positions: *where the head looks*.
- **attribution** — gradient×value per position (`sum ≈ prediction`): *how much each
  position pushes the score*.

(For tasks whose tokenisation is trivial — RNA secondary structure, protein contacts —
the demos in `../RNA/` and `../protein/` tokenise straight from a raw string instead.)
