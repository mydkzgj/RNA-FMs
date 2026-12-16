# encoding: utf-8
"""HOW TO: codon-optimize a coding sequence for mRNA stability with CDS-FM, holding the
encoded protein fixed.

    data   : the AausFP1 GFP coding sequence, under four species / assay contexts
    model  : build_model("cds-fm", heads="mRNA-Stability-Predictor")   <- the iCodon head
    output : one trajectory per context, in both directions
    extra  : the protein is re-translated and checked to be unchanged, and every run is
             scored every round

Two things separate this from the MPEPE optimization demo:

* ``vocab="synonymous"`` -- every replacement must encode the same amino acid, so the
  protein never changes. That is the codon-optimization setting; MPEPE used
  ``vocab="any"``, where the protein is free to change.
* the head reads a **sample-level context** (species, cell type, assay) alongside the
  sequence, so the *same* CDS has a different optimum in each of the four contexts. The
  context is passed as ``features=`` and is held fixed for a whole run.
* the search is **wider per round**: this script redraws 10 positions at once and keeps
  the best of 64 variants, where MPEPE moves one position at a time, so it passes
  ``n_positions``/``n_candidates`` explicitly. A redrawn position may also come back
  unchanged, so a candidate moves a *subset* of the ten -- which is why a round steps
  3-8 codons, not a flat 10.

``direction="min"`` runs the same search downhill, which de-optimizes the sequence -- the
honest control for "did the model learn stability, or just learn to move the score?".

DEFAULTS.

* ``precision="fp32"``. At these score magnitudes fp16 produces exact ties between
  candidates that are broken by row order, so a 1-ulp difference changes the winner and
  every round after it. That last bit flips with the CUDA allocation history of the
  process and no backend flag pins it down, which is enough to move the final score by
  ~0.1 r-mrs. fp32 has no such ties.
* ``features`` are built at full precision from the metadata. Rounding ``utrlenlog`` to
  6 decimals is invisible in fp16 but moves an fp32 score by ~1e-4, which is enough to
  pick a different winner, so the .csv carries the full repr.

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Stability-Optimization_iCodon.py
      PYTHONPATH=<repo-root> python mRNA-Stability-Optimization_iCodon.py --rounds 10
"""
import argparse
import csv
import os

import torch

from rnafm.data.constants import cds2protein
from rnafm.models import build_model
from rnafm.models.workflow.optimization import plot_trajectories

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
TARGET = "r-mrs"

# the head's categorical feature vocabularies (fixed order = one-hot index)
SPECIES = ["fish", "human", "mouse", "xenopus"]
CELL_TYPE = ["293t", "embryo mzt", "hela", "k562", "mES cells", "RPE"]
DATATYPE = ["aamanitin polya", "aamanitin ribo", "endogenous", "slam-seq"]

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--rounds", type=int, default=50,
               help="optimization rounds (default 50; "
                    "--rounds 10 for a quick look, which will land short)")
p.add_argument("--guide", default="attention", choices=["attention", "smooth", "uniform"],
               help="where to mutate: CTL attention, attention annealed to uniform, or uniform")
p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"],
               help="fp32 is reproducible run to run; fp16 is not")
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()


def onehot(value, vocab):
    t = torch.zeros(1, len(vocab))
    t[0, vocab.index(value)] = 1.0
    return t


def protein(cds):
    """Translate a CDS with the library's codon table (stop codons come back as None)."""
    return "".join(cds2protein.get(cds[i:i + 3]) or "*" for i in range(0, len(cds), 3))


# 1. MODEL -- CDS-FM backbone + the iCodon mRNA-stability head.
model, _ = build_model("cds-fm", heads="mRNA-Stability-Predictor")
model.to(args.device).eval()

# 2. DATA -- one row per context; the CDS is the same in all four.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Stability-Optimization_iCodon.csv")) as f:
    rows = list(csv.DictReader(f))
cds = rows[0]["sequence"]
wt_protein = protein(cds)
print(f"input CDS   : AausFP1  ({len(cds)} nt = {len(cds) // 3} codons)")
print(f"  protein   : {wt_protein[:50]}...  ({len(wt_protein)} aa)")

# `features` is what makes the context: the same sequence, read as a different sample.
# AausFP1 has no UTR of its own, so utrlenlog is taken from the iCodon metadata as the
# mean over rows sharing this exact (species, cell_type, datatype) triple -- NOT one
# global mean. cdslenlog is ln(len(cds)). Both are scaled by 1/10, which is what the head
# was trained on. The .csv stores them at full precision on purpose (see the docstring).
contexts = {}
for r in rows:
    contexts[r["name"]] = {
        "species": onehot(r["species"], SPECIES),
        "cell_type": onehot(r["cell_type"], CELL_TYPE),
        "datatype": onehot(r["datatype"], DATATYPE),
        "utrlenlog": torch.tensor([[float(r["utrlenlog"]) / 10.0]]),
        "cdslenlog": torch.tensor([[float(r["cdslenlog"]) / 10.0]]),
    }

# 3. CONTEXT -- the same CDS scored in each context. These differ, which is the whole
#    point of the sample-level features: stability is not a property of the sequence
#    alone.
print(f"\n{'context':44} {'wild-type':>10}")
for r in rows:
    score = model.predict(cds, name=r["name"], features=contexts[r["name"]],
                          precision=args.precision)
    print(f"{r['name']:44} {score:>+10.4f}")

# 4. OPTIMIZE -- each context, both directions. `vocab="synonymous"` holds the protein.
runs, summary = {}, []
for r in rows:
    name = r["name"]
    for direction in ("max", "min"):
        label = f"{name.split('#', 1)[1]}  {direction}"
        print(f"\n--- {label} ({args.rounds} rounds, {args.guide}-guided, synonymous, "
              f"{args.precision}) ---")
        traj = model.optimize(cds, rounds=args.rounds, guide=args.guide,
                              vocab="synonymous", direction=direction,
                              # redraw 10 positions at once and keep the best of 64 --
                              # wider than the library default
                              # (1 position, exhaustive) that MPEPE uses, and the single
                              # biggest factor in how far a run gets
                              n_positions=10, n_candidates=64,
                              precision=args.precision,
                              features=contexts[name], seed=args.seed,
                              device=args.device, batch_size=args.batch_size, name=name)
        if direction == "max":
            runs[label] = traj
        summary.append((label, traj))

# 5. CHECK -- a synonymous search must leave the protein alone. This is a real assertion,
#    not a print: if `vocab="synonymous"` were wrong, the run above would be meaningless.
print("\nprotein unchanged?")
for label, traj in summary:
    same = protein(traj.best_sequence) == wt_protein
    print(f"  {label:40} {'yes' if same else 'NO -- protein changed!':<22} "
          f"({traj.n_mutations} codons changed)")
    assert same, f"{label}: synonymous search changed the protein"

# 6. REPORT -- the eight runs, then the four stabilising trajectories.
print(f"\n{'run':40} {'start':>9} {'final':>9} {'gain':>9} {'codons':>7}")
for label, traj in summary:
    print(f"{label:40} {traj.start_score:>+9.4f} {traj.scores[-1]:>+9.4f} "
          f"{traj.scores[-1] - traj.start_score:>+9.4f} {traj.n_mutations:>7}")

png = plot_trajectories(runs, name="AausFP1_stability-optimization", target=TARGET)
print(f"\nsaved trajectory plot -> {png}")
