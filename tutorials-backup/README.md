# Tutorials — how to use `rnafm`

Short, self-contained scripts showing **how to build a model and run it** on each
task. Every model is assembled the same way:

```python
from rnafm.models import build_model
model, alphabet = build_model("<zoo-name>", heads="<Head-Arch>")
```

Each demo prints **what the input is → the model → the output** (and, for the CTL
mRNA heads, the attribution / attention weight — *which positions drive the score*).
For a task prediction use `build_model(name, heads=...)`; for **embeddings /
representations** use `build_backbone(name)` (see the embedding-extraction demos).

| folder | tasks |
|---|---|
| [`mRNA/`](mRNA/)       | expression (regression + classification), stability, degradation (cell/solu), ribosome load — CDS-FM & the combined mRNA-FMs backbone, with CTL interpretability; + CDS-FM embedding extraction |
| [`RNA/`](RNA/)         | RNA secondary structure + ncRNA embedding extraction — RNA-FM |
| [`protein/`](protein/) | protein residue contacts — ESM-2 / ESM-2-3B / ESM-1b |

```bash
PYTHONPATH=<repo-root> python tutorials/mRNA/mRNA-Expression-Regression_mRFP.py
PYTHONPATH=<repo-root> python tutorials/RNA/RNA-Secondary-Structure.py
PYTHONPATH=<repo-root> python tutorials/protein/Protein-Contact-Prediction.py
```

Models download from the private HF repo `mydkzgj/RNA-FMs` (needs a token via
`HF_TOKEN` / `huggingface-cli login`); the ESM protein backbones download from the
public fair-esm hub. List everything available with:

```python
from rnafm.models import list_models      # ['cds-fm', 'esm-1b', 'esm-2', 'esm-2-3b', 'mrna-fm', 'rna-fm']
```

> Want to check the library reproduces the *original* published numbers rather than
> learn the API? That's the golden-based **verification suite** in [`../verification/`](../verification/),
> not here.
