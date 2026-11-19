# Verification suite — does `rnafm` reproduce the original results?

Per-task **verification** that the refactored `rnafm` model zoo reproduces the
ORIGINAL ESM-GeneralSeq results — **both the forward prediction and the CTL
explanations (attention weight + attribution)** — for a few committed samples.
This is a correctness check on the library, **not** a usage tutorial (for
"how do I use this?" see `../tutorials/`). Each model is built the standard way:
`build_model(name, heads="<Arch>")`.

Each task is one script; run it and it prints per-sample diffs + a verdict:

```bash
PYTHONPATH=<repo-root> python mRNA-Expression-Regression_mRFP.py       # CDS-FM  (single)
PYTHONPATH=<repo-root> python mRNA-Expression-Classification_MPEPE.py  # CDS-FM  (single)
PYTHONPATH=<repo-root> python mRNA-Stability-Regression_iCodon.py      # CDS-FM  (single, +extra feats)
PYTHONPATH=<repo-root> python mRNA-Degradation-Cell_CombOpt.py         # mRNA-FMs (combined)
PYTHONPATH=<repo-root> python mRNA-Degradation-Solu_CombOpt.py         # mRNA-FMs (combined)
PYTHONPATH=<repo-root> python mRNA-RibosomeLoad-Cell_CombOpt.py        # mRNA-FMs (combined)
```

They need only `import rnafm` + HF access to the private repo `mydkzgj/RNA-FMs`
(token via `HF_TOKEN` / `huggingface-cli login`). **No server / ESM-GeneralSeq at
runtime** — the reference is baked into committed golden files under
`data/verification/<task>.pt`.

## What each script checks (vs the ESM-GeneralSeq work_space)

| script | build_model call | backbone | target | eval set |
|---|---|---|---|---|
| `mRNA-Expression-Regression_mRFP.py`      | `build_model("cds-fm", heads="mRNA-Expression-Regressor")`  | CDS-FM (single)    | `pe`         | test |
| `mRNA-Expression-Classification_MPEPE.py` | `build_model("cds-fm", heads="mRNA-Expression-Classifier")` | CDS-FM (single)    | `pe-cls`     | Laccase-13B22 |
| `mRNA-Stability-Regression_iCodon.py`     | `build_model("cds-fm", heads="mRNA-Stability-Predictor")`   | CDS-FM (single)    | `r-mrs`      | test-protein-7263 |
| `mRNA-Degradation-Cell_CombOpt.py`        | `build_model("mrna-fm", heads="mRNA-Deg-Cell-Predictor")`   | mRNA-FMs (combined)| `r-deg-cell` | trainval |
| `mRNA-Degradation-Solu_CombOpt.py`        | `build_model("mrna-fm", heads="mRNA-Deg-Solu-Predictor")`   | mRNA-FMs (combined)| `r-deg-solu` | trainval |
| `mRNA-RibosomeLoad-Cell_CombOpt.py`       | `build_model("mrna-fm", heads="mRNA-RBL-Cell-Predictor")`   | mRNA-FMs (combined)| `r-rbl-cell` | trainval |

Latest run — all MATCH:

| task | prediction | attention weight | attribution |
|---|---|---|---|
| mRFP   | 0 | 8.9e-8 | 2.6e-7 |
| MPEPE  | 0 | 2.5e-7 | 1.2e-6 |
| iCodon | 0 | 1.4e-6 | 9.4e-7 |
| Deg-Cell | 0 | 6.0e-8 | 6.1e-8 |
| Deg-Solu | 0 | 1.8e-8 | 8.9e-8 |
| RBL-Cell | 0 | 5.4e-8 | 5.2e-8 |

- **prediction** = raw `rnafm` forward output. `ref_pred` = the ORIGINAL model's forward
  output (bs=1), so prediction matches to **0** (both are the same model at bs=1). The
  generator also cross-checks `ref_pred` against the work_space `pd_*.csv`: for expression
  / iCodon they agree to ~1e-7 (the csv IS that model's saved prediction); for CombOpt
  deg/rbl the `pd_trainval.csv` is a *different* artefact (aggregated / non-forward) and
  differs by up to ~8e-2 — so we verify against the model forward, not that csv.
- **attention weight** = cls-query attention over positions, mean over heads, ensemble-mean over folds.
- **attribution** = per-position gradient attribution (`einsum("bnhd,bmhd,bhmn->bmn", v, grad, atten_weight)[:,0,:]`), (summed over folds for ensembles); `sum_pos(attr) ≈ prediction`.
- **iCodon** is a single (non-ensemble) `ctl-m` head with 5 sample-level extra features
  (species/cell_type/datatype/utr&cds-len) fused at the cls position; those tensors ride
  inside the golden and are fed into the forward input dict automatically.
- **deg/rbl** use the combined mRNA-FMs backbone; the multi-stream token dict rides inside
  the golden. CombOpt attribution/attenweight references are trainval-only (bs=1), so these
  demos use the trainval set.

## Regenerating the golden files (only when the reference or samples change)

`_generate_golden.py` distils N samples from the ESM-GeneralSeq work_space into
`data/verification/<task>.pt` (tokens + extra feats + `ref_pred` from the reference
model forward + reference attenweight/attribution rows). It is the ONLY piece that
touches ESM-GeneralSeq, is read-only w.r.t. it, and runs on the server (redevelop deps):

```bash
python _generate_golden.py --task regressor   # regressor|classifier|icodon|deg-cell|deg-solu|rbl-cell
```

Files: `_tasks.py` (task registry + reference paths), `_generate_golden.py` (server-only
golden builder), `_verify.py` (shared engine), and one thin script per task.
This is the self-contained, committed-golden verification suite (the older two-process
flow under `tutorials/mRNA-expression-verification/` has been removed — this replaces it).
