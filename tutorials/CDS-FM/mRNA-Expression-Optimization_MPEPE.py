# encoding: utf-8
"""HOW TO: optimize a coding sequence for heterologous protein expression with CDS-FM,
using the CTL's own attention weight to choose where to mutate.

    data   : the MPEPE E. coli design folds -- Laccase-13B22 (25 CDSs) and FAD-AtGDH (19),
             each a wild type plus single-site variants with measured relative expression
    model  : build_model("cds-fm", heads="mRNA-Expression-Ranker")   <- the scoring oracle
    output : one trajectory per guide, scored every round
    extra  : the uniform-position baseline, and where the search actually mutated

This is the third step of the CTL loop -- prediction -> attribution -> **optimization**.
Each round: score the current sequence, read its attention weight, draw positions from
that weight, score a batch of replacement candidates, keep the best. The parent is always
among the candidates, so the score never drops.

The oracle is the cross-protein **ensemble ranker** (20 folds), the same head the paper
optimizes against. It never saw these folds in training, and it is a *ranker*: it orders
variants, it does not predict the fold-change. Section 3 prints the Spearman it achieves
on this fold (+0.51 / +0.55).

Two things separate this from the iCodon stability demo:

* ``vocab="any"`` -- any codon may replace any codon, so the protein may change. That is
  the heterologous-expression setting of this dataset. iCodon used ``"synonymous"``,
  which holds the protein fixed. Expect the optimum here to be a different protein.
* the design start is **not the wild type**: ``R431D`` for
  Laccase-13B22 and ``E469E`` for FAD-AtGDH -- mid-ranked fold members, marked
  ``is_design_start`` in the .csv.

DEFAULTS.

* ``precision="fp32"``. At these score magnitudes fp16 produces exact ties between
  candidates that are broken by row order, so a 1-ulp difference changes the winner and
  every round after it -- and that last bit moves with the CUDA allocation history of the
  process. fp32 has no such ties.
* ``n_positions=10, n_candidates=64`` -- redraw 10 positions per step, score a batch
  of 64.
* ``--rounds`` counts hill-climbing steps. The plotted trajectory .csv stores one row
  per 25 of them, so ``--rounds 100`` spans its first 4 rows and ``--rounds 2500`` the
  whole of it.

Self-contained: needs only the installed `rnafm` + the two example `.csv` files.
Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Optimization_MPEPE.py
      PYTHONPATH=<repo-root> python mRNA-Expression-Optimization_MPEPE.py --rounds 2500
"""
import argparse
import csv
import os

import torch

from rnafm.models import build_model
from rnafm.models.workflow.optimization import plot_trajectories

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
FOLD_CSV = os.path.join(EXAMPLE_DIR, "mRNA-Expression-Optimization_MPEPE.csv")
TARGET = "pe-cls"

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", default="Laccase-13B22", choices=["Laccase-13B22", "FAD-AtGDH"])
p.add_argument("--rounds", type=int, default=100,
               help="hill-climbing steps (default 100; "
                    "the published run is 2500 for Laccase-13B22, 1900 for FAD-AtGDH)")
p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"],
               help="fp32 is reproducible run to run; fp16 is not")
p.add_argument("--batch-size", type=int, default=64, help="candidates scored per forward")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--skip-baseline", action="store_true", help="only run the guided search")
args = p.parse_args()


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for k, i in enumerate(order):
            r[i] = k
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - 6 * d2 / (n * (n * n - 1))


# 1. MODEL -- CDS-FM backbone + the 20-fold ensemble ranker that scores candidates.
model, _ = build_model("cds-fm", heads="mRNA-Expression-Ranker")
model.to(args.device).eval()

# 2. DATA -- the design fold. `measured_rel_expression` is the wet-lab value relative to
#    that fold's wild type (1.0), so 20.77 means "21x the wild type". `pe_cls`
#    is the head's fp32 score for the same CDS, stored with the fold.
with open(FOLD_CSV) as f:
    fold = [r for r in csv.DictReader(f) if r["dataset"] == args.dataset]
start = next(r for r in fold if r["is_design_start"] == "1")
print(f"dataset     : {args.dataset}  ({len(fold)} CDSs in the design fold)")
print(f"design start: {start['name']}  ({len(start['sequence'])} nt = "
      f"{len(start['sequence']) // 3} codons, measured "
      f"{float(start['measured_rel_expression']):.2f}x wild type)")

# 3. IS THE ORACLE ANY GOOD? -- the head is a ranker, so score it as one. Absolute
#    pe-cls values sit in a narrow band and are NOT fold-changes; only the order means
#    anything. This replaces comparing a prediction against a measurement directly,
#    which would be meaningless on different scales.
meas = [float(r["measured_rel_expression"]) for r in fold]
pred = [float(r["pe_cls"]) for r in fold]
print(f"\noracle on this fold: spearman(measured, pe-cls) = {spearman(meas, pred):+.3f} "
      f"over {len(fold)} CDSs")
print(f"{'name':22} {'measured':>10} {'pe-cls':>9}")
ordered = sorted(fold, key=lambda r: -float(r["measured_rel_expression"]))
for r in ordered[:3] + [{"name": "...", "measured_rel_expression": "", "pe_cls": ""}] + ordered[-2:]:
    m = f"{float(r['measured_rel_expression']):.2f}x" if r["measured_rel_expression"] else ""
    s = f"{float(r['pe_cls']):+.4f}" if r["pe_cls"] else ""
    print(f"{r['name']:22} {m:>10} {s:>9}")

# 4. OPTIMIZE -- attention-guided, then the uniform-position baseline. The baseline is
#    actually run, not assumed to lose.
runs, summary = {}, []
for guide in ("attention",) if args.skip_baseline else ("attention", "uniform"):
    print(f"\n--- {guide}-guided ({args.rounds} rounds, vocab=any, "
          f"{args.precision}) ---")
    traj = model.optimize(start["sequence"], rounds=args.rounds, guide=guide,
                          vocab="any", direction="max",
                          # redraw 10 positions per step, score a batch of 64
                          n_positions=10, n_candidates=64,
                          precision=args.precision,
                          seed=args.seed, device=args.device,
                          batch_size=args.batch_size, name=start["name"])
    runs[f"{guide}-guided"] = traj
    summary.append((guide, traj))

# 5. WHERE DID IT MUTATE -- is the search hitting the codons the CTL itself calls
#    regulatory? Attribution (what *drives* the score) is a different signal from the
#    attention weight that steered the search, so this is a real check, not a tautology.
WINDOW_NT, TOP_K = 60, 7
_, attenweight, attribution, _ = model.attribute(start["sequence"], name=start["name"])
# attribution[0] is the cls slot, so token slot i+1 is codon i
codon_attr = attribution[1:1 + WINDOW_NT // 3].abs()
top_codons = sorted(codon_attr.topk(min(TOP_K, len(codon_attr))).indices.tolist())
share = float(attenweight[1:1 + WINDOW_NT // 3].sum() / attenweight.sum())
print(f"\nattention in the first {WINDOW_NT} nt: {share:.1%} of the total "
      f"(over {len(start['sequence'])} nt)")
print(f"top-{TOP_K} codons by |attribution| in that window: {top_codons}")
for label, traj in runs.items():
    changed = traj.mutated_positions()
    hit = sorted(set(changed) & set(top_codons))
    in_window = [c for c in changed if c < WINDOW_NT // 3]
    print(f"  {label:18} changed {len(changed):>3} codons ({len(in_window)} in window), "
          f"{len(hit)}/{len(top_codons)} of the top-{TOP_K}: {hit}")

# 6. REPORT -- summary, trajectory plot, and the guided trajectory as FASTA.
print(f"\n{'run':20} {'start':>9} {'final':>9} {'gain':>9} {'codons changed':>15}")
for label, traj in runs.items():
    print(f"{label:20} {traj.start_score:>+9.4f} {traj.scores[-1]:>+9.4f} "
          f"{traj.scores[-1] - traj.start_score:>+9.4f} {traj.n_mutations:>15}")

png = plot_trajectories(runs, name=f"{start['name']}_expression-optimization",
                        target=TARGET)
fasta = summary[0][1].to_fasta(f"{start['name']}_{summary[0][0]}-guided_trajectory.fasta",
                               every=max(1, args.rounds // 4))
print(f"\nsaved trajectory plot   -> {png}")
print(f"saved guided trajectory -> {fasta}")
