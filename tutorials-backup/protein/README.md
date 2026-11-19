# Protein how-to demos

| script | model | output |
|---|---|---|
| `Protein-Contact-Prediction.py` | `build_model("esm-2", heads="Protein-Contact-Predictor")` | `p-contact` — an (L×L) contact probability map |

```bash
PYTHONPATH=<repo-root> python tutorials/protein/Protein-Contact-Prediction.py
```

The ESM protein backbones come from the public **fair-esm** hub, wired through the same
`build_backbone` + `build_head` path as the RNA/mRNA models — so the contact predictor
is just another registered head. Swap the backbone freely:

```python
build_model("esm-2",    heads="Protein-Contact-Predictor")   # 650M
build_model("esm-2-3b", heads="Protein-Contact-Predictor")   # 3B
build_model("esm-1b",   heads="Protein-Contact-Predictor")   # ESM-1b
```

Protein sequences tokenise straight from a raw string via `alphabet.get_batch_converter()`.
