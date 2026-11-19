# Tutorials — how to use `rnafm`

Short, self-contained scripts, **organised by foundation model**. Each demo prints
*what the input is → the model → the output* (and, for the CTL mRNA heads, the
attribution / attention weight). Build a task head with `build_model(name, heads=...)`;
get raw embeddings with `build_backbone(name)`.

| folder | model(s) | tasks |
|---|---|---|
| [`CDS-FM/`](CDS-FM/)     | `build_model("cds-fm", ...)` / `build_backbone("CDS-FM")` | mRNA expression (regression + classification), stability (iCodon), **attention-guided CDS optimization**, CDS embeddings — all with CTL interpretability |
| [`RNA-FM/`](RNA-FM/)     | `build_model("rna-fm", ...)` / `build_backbone("RNA-FM")` | RNA secondary structure, ncRNA embeddings, RNA family clustering, 5'UTR function (MRL) — the last two migrated from the original RNA-FM tutorials |
| [`mRNA-FMs/`](mRNA-FMs/) | `build_model("mrna-fm", ...)`                             | mRNA degradation (cell / in-solution), ribosome load — the combined 5'UTR + CDS + 3'UTR backbone, with CTL interpretability |
| [`ESM/`](ESM/)           | `build_model("esm-2" / "esm-2-3b" / "esm-1b", ...)`       | protein residue contacts |

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Regression_mRFP.py
PYTHONPATH=<repo-root> python tutorials/RNA-FM/RNA-Secondary-Structure.py
PYTHONPATH=<repo-root> python tutorials/ESM/Protein-Contact-Prediction.py
```

**Each script is self-contained** — grab one `.py` and run it; it depends only on the
installed `rnafm` library (and, for the mRNA demos, its example input (a readable `.csv`) in the folder's own
`examples/` subdir, e.g. `CDS-FM/examples/`). The CTL interpretability is a **library**
utility, `rnafm.models.utils`
(`interpret_ctl` to extract attribution / attention weight, `plot_interpretability` to
visualise it), and the optimization that builds on it is `rnafm.design`
(`optimize` to run an attention-guided search, `plot_trajectories` to compare runs).
Models download from the private HF repo `mydkzgj/RNA-FMs`
(token via `HF_TOKEN` / `huggingface-cli login`); ESM backbones from the public fair-esm hub.

```python
from rnafm.models import list_models      # ['cds-fm', 'esm-1b', 'esm-2', 'esm-2-3b', 'mrna-fm', 'rna-fm']
```

> Checking the library reproduces the *original published numbers* rather than learning
> the API? That's the golden-based **verification suite** in [`../verification/`](../verification/).
