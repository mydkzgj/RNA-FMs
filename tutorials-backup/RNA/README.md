# RNA how-to demos

RNA-FM is a **non-coding-RNA** foundation model.

| script | model | output |
|---|---|---|
| `RNA-Secondary-Structure.py`   | `build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")` | `r-ss` — an (L×L) base-pairing probability map |
| `ncRNA-Embedding-Extraction.py`| `build_backbone("RNA-FM")`                                | per-nucleotide + pooled embeddings (640-d) |

```bash
PYTHONPATH=<repo-root> python tutorials/RNA/RNA-Secondary-Structure.py
PYTHONPATH=<repo-root> python tutorials/RNA/ncRNA-Embedding-Extraction.py
```

RNA-FM tokenises at the nucleotide level, so you go straight from a raw RNA string via
`alphabet.get_batch_converter()`. For a **prediction** use `build_model(..., heads=...)`;
for **representations** use `build_backbone(...)` and read `out["representations"][layer]`.
The SS head was trained on several datasets — pick one with `@`:
`RNA-SS-Predictor@{PDB-All, PDB-TR1, RNAStralign, bpRNA}`.
