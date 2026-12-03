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
| `mRNA-Stability-Optimization_iCodon.py`   | `build_model("cds-fm", heads="mRNA-Stability-Predictor")`   | **trajectories** per species / assay context, both directions | trajectory curves (4 contexts vs published) |
| `mRNA-Expression-Motif_mRFP.py`           | `build_model("cds-fm", heads="mRNA-Expression-Regressor")`  | a **weighted motif** over a cohort of sequences | sequence logo (y = attribution, not bits) |
| `mRNA-Embedding-Extraction.py`            | `build_backbone("CDS-FM")`                                  | per-codon + pooled embeddings (1280-d) | — |

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Regression_mRFP.py
```

## Motifs (attribution over a *cohort*)

`model.attribute(cds)` explains one sequence. `model.motif(sequences, region=...)` —
over `rnafm.models.workflow.motif` — folds the same attribution over a whole set:

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Motif_mRFP.py
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Motif_mRFP.py --limit 40   # quick smoke run
```

Per position, each sequence's attribution is placed on the base it actually carries and
averaged over the **whole** cohort, so a cell is `freq(base) × mean(attribution | carriers)`
— a rare-but-rewarded base reads smaller than its effect on any one sequence, by design.

**The y-axis is attribution, not information.** This is not a PWM: letter heights are in
the head's own units, they are signed (a letter below the axis is a base the head
penalises), and columns do not sum to a constant.

The example cohort is the mRFP expression test set — 626 synonymous variants of one
protein, 678 nt, designed as high-CAI (307) and low-CAI (319) at matched GC content
(0.502 vs 0.504). H/L is the *design* class, not a measurement, but it tracks the wet lab:
mean measured expression 37,044 against 19,994.
Being synonymous variants, only third codon bases differ, so the published window is the
first 30 nt and the script prints which of its positions actually vary before drawing
anything. `examples/mRNA-Expression-Motif_mRFP_reference-motif.csv` holds the published
matrices for both cohorts, built from the reference engine's own attribution dump, and
section 4 checks against them.

Two separate things are verified, and they are verified to different tolerances. The
motif **arithmetic** is bit-for-bit: fed the published attribution dump, `weighted_motif()`
reproduces the figure scripts' own matrices exactly — `0.0e+00` on five of the six
model × cohort combinations and `8.7e-19` (summation order) on the sixth, across
CDS-FM, CodonBERT and RNA-FM. The **attribution** underneath is a separate fp32 backward
pass and agrees with the dump to `1.3e-07` per codon at correlation `1.00000`; averaged
over a few hundred sequences most of that cancels, so the end-to-end check in section 4
lands at `5.49e-09` (H) and `6.71e-09` (L) — near zero, but not at it, and the script
prints the number rather than asserting equality.

The figure is three tracks sharing one x axis: **attention** (where the head looks),
**attribution** per position (the row sum of the matrix — what the logo's letters come to
once the rewarded and penalised bases cancel, which a stacked logo cannot show), and the
logo itself. Each gets its own panel rather than a second y axis on the logo: two scales
in one frame put one of the zeros in the wrong place, and a near-zero attention then draws
below the logo baseline and reads as a negative weight, which attention never is.

`frequency_motif()` is the same fold with the attribution set to 1 — a plain PWM, there
so you can see what the attribution adds over base composition. `score_with_motif()`
scores a new sequence against a frequency matrix (`log_odds` by default). The logo needs
`logomaker`; without it the matrices still print and are written to `.csv`.

## Optimization (prediction → attribution → **optimization**)

Two scripts close the CTL loop: instead of only scoring a sequence, they use the head's
own attention weight to decide *where* to mutate, score a batch of replacements, and keep
the best — `model.optimize(...)`, over `rnafm.models.workflow.optimization`.

Both reproduce the reference implementation (`ESM-GeneralSeq`) **exactly**: with
`sampler="reference"`, `precision="fp32"` and `seed=0`, every round's sequence is
identical and every score is bit-identical, not merely inside a spread over seeds. The
two settings that make that true are documented at the top of each script and are the
defaults, so a plain run is the reproducing run.

### Expression optimization (protein free to change)

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Optimization_MPEPE.py                  # 100 rounds = the first 4 reference epochs
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Optimization_MPEPE.py --rounds 2500    # the whole published run
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Expression-Optimization_MPEPE.py --dataset FAD-AtGDH
```

The oracle is the 20-fold **ensemble ranker** (`heads="mRNA-Expression-Ranker"`), which
never saw these folds in training, so nothing is re-trained per target. It is a *ranker*:
`pe-cls` values sit in a narrow band and are not fold-changes, so the script scores it as
one — Spearman against the wet-lab relative expression is `+0.507` on Laccase-13B22
(n=25) and `+0.554` on FAD-AtGDH (n=19). A search is only as good as the oracle steering
it, and that is the number to judge it by.

The design start is **not** the wild type: the reference optimizes `R431D` (measured 2.48×
wild type) for Laccase-13B22 and `E469E` (1.35×) for FAD-AtGDH. Both are marked
`is_design_start` in `examples/mRNA-Expression-Optimization_MPEPE.csv`, which also carries
the whole fold — wild type plus single-site variants, with measured relative expression
and the reference's fp32 `pe-cls`.

**One reference "epoch" is not one round.** The reference runs the design loop over the
fold's dataloader at `BATCH_SIZE: 1`, so its 100 epochs are 100 × 25 = 2500 hill-climbing
steps on Laccase-13B22 (25 CDSs in the fold) and 100 × 19 = 1900 on FAD-AtGDH.
`examples/mRNA-Expression-Optimization_MPEPE_reference-trajectory.csv` therefore stores
one row per epoch with the round it corresponds to, and the script diffs against it at
exactly those rounds. Laccase-13B22, `R431D`, `--rounds 100`:

| guide | epoch | round | reference | this implementation | diff |
|---|---|---|---|---|---|
| attention | 1 | 25 | +5.62685251 | +5.62685251 | 0 |
| attention | 2 | 50 | +6.59091663 | +6.59091663 | 0 |
| attention | 3 | 75 | +7.24181986 | +7.24181986 | 0 |
| attention | 4 | 100 | +7.96609879 | +7.96609879 | 0 |
| uniform | 1 | 25 | +2.69203734 | +2.69203734 | 0 |
| uniform | 2 | 50 | +4.04971790 | +4.04971790 | 0 |
| uniform | 3 | 75 | +4.54702997 | +4.54702997 | 0 |
| uniform | 4 | 100 | +5.05813360 | +5.05813360 | 0 |

`guide="uniform"` (random position choice) is the baseline and it is checked against its
own reference trajectory, not only hoped to lose: over these 100 rounds attention reaches
`+7.97` and uniform `+5.06` from the same `−1.94` start.

The whole published run has been walked for **both datasets and both guides** — 4 × 101
epochs, 2500 rounds each on Laccase-13B22 and 1900 on FAD-AtGDH. All four are
sequence-identical to the reference at every saved epoch, not merely equal in score: 0
sequence mismatches, 0 score mismatches, no divergent epoch. Final epoch, Laccase-13B22
`+9.58543587` (attention) / `+8.97009945` (uniform); FAD-AtGDH `+9.82265949` /
`+9.68060589`.

### Codon optimization, with the protein held fixed

```bash
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Stability-Optimization_iCodon.py              # 50 rounds = the reference run
PYTHONPATH=<repo-root> python tutorials/CDS-FM/mRNA-Stability-Optimization_iCodon.py --rounds 10  # quick look, lands short
```

Two extra constraints that the MPEPE demo does not have:

* `vocab="synonymous"` — every replacement encodes the same amino acid, so the protein
  never changes. The script re-translates each result and **asserts** this, rather than
  only claiming it.
* `features={...}` — the iCodon head reads a sample-level context (species, cell type,
  assay) next to the sequence, and raises if it is missing. The same AausFP1 CDS is
  optimized under four contexts, and its wild-type score already differs between them:
  stability is not a property of the sequence alone. The `.csv` stores `utrlenlog` /
  `cdslenlog` at full precision on purpose — rounding `utrlenlog` to 6 decimals is
  invisible in fp16 but moves an fp32 score by ~1e-4, enough to pick a different winner.

Here one reference epoch *is* one round (each iCodon fold holds a single CDS), so 50
rounds is the whole published run. Attention-guided, synonymous (`r-mrs`; higher = more
stable):

| context | wild type | optimized | reference | de-optimized | reference |
|---|---|---|---|---|---|
| human · 293t · endogenous | +0.0426 | **+0.7031** | +0.7031 | −1.3503 | −1.3503 |
| fish · embryo mzt · aamanitin polya | −0.5492 | **+0.4847** | +0.4847 | −1.2611 | −1.2611 |
| mouse · mES cells · slam-seq | +0.0553 | **+0.8803** | +0.8803 | −1.7218 | −1.7218 |
| xenopus · embryo mzt · aamanitin ribo | +0.0083 | **+0.5998** | +0.5998 | −0.8018 | −0.8018 |

All eight runs land on the reference to `0.00e+00` and all eight pass the re-translation
assertion. `direction="min"` de-optimizes — the control for "did the model learn
stability, or only learn to move its own score?". A third guide, `guide="smooth"`,
cosine-anneals from attention toward uniform (λ 0.9 → 0.1).

Over the full grid — 4 contexts × 3 guides (`attention`, `smooth`, `uniform`) × 2
directions = 24 cells — fp32 agrees with the reference on **24/24**: all 50 rounds
sequence-identical in every cell.

### Why the defaults are fp32 and `sampler="reference"`

* **`precision="fp32"`.** The reference engine defaults to `SOLVER.APEX.OPT_LEVEL="O1"`,
  i.e. fp16 autocast. At these score magnitudes fp16 produces *exact ties* between
  candidates, broken by row order, so a 1-ulp difference changes the winner and every
  round after it — and that last bit moves with the CUDA allocation history of the
  process, which no backend flag pins down. This is not specific to this port: the
  reference's own two runs of the identical config (`Optimization/` and
  `Optimization-back/`) agree on all 51 records in only **5 of 24 cells**, diverge as
  early as round 1, and end up to `0.12` `r-mrs` apart. fp16 trajectories are not
  reproducible by anyone, the reference included. fp32 has no such ties.
* **`sampler="reference"`.** A line-by-line transcription of the reference's
  `mutate_inputs` *draw sequence*, redundant draws included, so the pseudo-random stream
  is consumed in the same order. The alternative, `sampler="independent"`, draws from the
  same distributions in a cleaner order; over a paired 240-run sweep (4 contexts × 3
  guides × 2 directions × 10 seeds, 120 pairs) the two are indistinguishable — pooled
  gain `+0.9508` vs `+0.9455`, difference `−0.005 ± 0.008`, paired `t = −0.63`, 57/120
  wins — so `reference` is the default on the strength of reproducing the published
  trajectories, not on performance.
* **Search breadth** is passed explicitly in both scripts: `n_positions=10`,
  `n_candidates=64` — the reference redraws 10 positions per step and scores a fixed batch
  of 64. A redrawn position may come back carrying the codon it already had, so a
  candidate moves a *subset* of the ten and one batch spans the 1- through 10-mutation
  neighbourhoods; that is why the reference's iCodon rounds step 3–8 codons rather than a
  flat 10.

The prediction demos load a real coding sequence per task from a readable `examples/*.csv`
and call `model.predict(cds)` / `model.attribute(cds)` — the method reads the codon
vocabulary off the alphabet, so you no longer pass `k_mer=3` by hand;
each script is otherwise self-contained. The CTL interpretability (attribution +
attention weight) is visualised via `plot_interpretability(..., aggregation=...)` — see
`../mRNA-FMs/README.md` / the top README for the aggregation modes.
