# RNA-FM tutorials

RNA-FM is the **non-coding-RNA** foundation model (nucleotide tokenisation, 12 layers, 640-d).

| script | model | output |
|---|---|---|
| `RNA-Secondary-Structure.py`    | `build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")` | `r-ss` — an (L×L) base-pairing probability map |
| `ncRNA-Embedding-Extraction.py` | `build_backbone("RNA-FM")`                                | per-nucleotide + pooled embeddings (640-d) |
| `RNA-Family-Clustering.ipynb`   | `build_backbone("RNA-FM")`                                | RNA-FM embeddings → t-SNE cluster + classify RNA families |
| `UTR-Function-Prediction.py`    | `build_backbone("RNA-FM")` + a 1D-CNN                     | 5'UTR ribosome load (MRL) regression |

```bash
PYTHONPATH=<repo-root> python tutorials/RNA-FM/RNA-Secondary-Structure.py
PYTHONPATH=<repo-root> python tutorials/RNA-FM/ncRNA-Embedding-Extraction.py
```

RNA-FM tokenises at the nucleotide level, so you go straight from a raw RNA string via
`alphabet.get_batch_converter()`. Prediction → `build_model(..., heads=...)`;
representations → `build_backbone(...)` then `out["representations"][layer]`.

## Legacy tutorials (migrated to `build_backbone("RNA-FM")`)

`RNA-Family-Clustering` and `UTR-Function-Prediction` are the original RNA-FM usage
tutorials. The only change is the backbone loader — `rnafm.pretrained.rna_fm_t12()` →
`build_backbone("RNA-FM")` — which loads the **identical weights** (verified:
`build_backbone("RNA-FM")` embeddings vs the original `fm_old.pretrained.rna_fm_t12()`,
max|diff| = 0), so every downstream result (clustering, MRL) is unchanged.

They are full pipelines and need their **own datasets** to run end-to-end:
- Family clustering: RNA-family FASTA files (see the notebook's data cell).
- UTR: `wget "https://proj.cse.cuhk.edu.hk/rnafm/api/download?filename=GSM4084997_varying_length_25to100.csv" -O data/GSM4084997_varying_length_25to100.csv`

(UTR is placed here **by model** — RNA-FM is the embedder — even though a 5'UTR is an mRNA region.)
