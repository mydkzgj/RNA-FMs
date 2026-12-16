# Tutorials — how to use `rnafm`

Short, self-contained scripts, **organised by foundation model**. Each demo prints
*what the input is → the model → the output* (and, for the CTL mRNA heads, the
attribution / attention weight). Build a task head with `build_model(name, heads=...)`;
get raw embeddings with `build_backbone(name)`.

| folder | model(s) | tasks |
|---|---|---|
| [`CDS-FM/`](CDS-FM/)     | `build_model("cds-fm", ...)` / `build_backbone("CDS-FM")` | mRNA expression (regression + classification), stability (iCodon), **weighted motifs** over a cohort, **attention-guided CDS optimization** (free or synonymous-only), CDS embeddings — all with CTL interpretability |
| [`RNA-FM/`](RNA-FM/)     | `build_model("rna-fm", ...)` / `build_backbone("RNA-FM")` | RNA secondary structure, ncRNA embeddings, RNA family clustering, 5'UTR function (MRL) |
| [`mRNA-FMs/`](mRNA-FMs/) | `build_model("mrna-fms", ...)`                             | mRNA degradation (cell / in-solution), ribosome load — the combined 5'UTR + CDS + 3'UTR backbone, with CTL interpretability |
| [`ESM/`](ESM/)           | `build_model("esm-2" / "esm-2-3b" / "esm-1b", ...)`       | protein residue contacts |

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Regression_mRFP.py
PYTHONPATH=<repo-root> python tutorials/RNA-FM/RNA-Secondary-Structure.py
PYTHONPATH=<repo-root> python tutorials/ESM/Protein-Contact-Prediction.py
```

**Each script is self-contained** — grab one `.py` and run it; it depends only on the
installed `rnafm` library (and, for the mRNA demos, its example input (a readable `.csv`) in the folder's own
`examples/` subdir, e.g. `CDS-FM/examples/`). The three steps of the CTL loop are
**methods on the model**, which tokenise for you — `model.predict(seq)`,
`model.attribute(seq)`, `model.optimize(seq)` — over the library's
`rnafm.models.workflow` (one module per step: `prediction`, `attribution`,
`optimization`). `model.motif(seqs)` reads attribution across a whole *cohort* rather
than one sequence, over `...workflow.motif`, and draws it as a sequence logo whose y axis
is attribution, not bits. The plotting helpers take no model, so scripts import those
directly: `plot_interpretability` from `...workflow.attribution`, `plot_motif_logo` from
`...workflow.motif`, `plot_trajectories` from `...workflow.optimization`.
Models download from the public HF repo `mydkzgj/RNA-FMs`, no token needed; ESM backbones
from the public fair-esm hub.

```python
from rnafm.models import list_models      # ['rna-fm', 'cds-fm', 'mrna-fms', 'esm-1b', 'esm-2', 'esm-2-3b']
```
