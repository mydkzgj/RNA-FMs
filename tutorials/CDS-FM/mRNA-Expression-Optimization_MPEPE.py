# encoding: utf-8
"""HOW TO: optimize a coding sequence for protein expression with CDS-FM, using the
CTL's own attention weight to choose where to mutate.

    data   : the Laccase-13B22 wild-type CDS (+ two published reference variants)
    model  : build_model("cds-fm", heads="mRNA-Expression-Ranker")   <- the scoring oracle
    output : a trajectory of improving variants (predicted `pe-cls` per round)
    extra  : the same run with uniform (random) position choice, as the baseline

This is the third step of the CTL loop -- prediction -> attribution -> **optimization**.
Each round: score the current sequence, read its attention weight, pick a position from
that weight, score every allowed replacement codon there, keep the best. The parent is
always among the candidates, so the score never drops.

The oracle is the cross-protein **ensemble ranker** (20 folds) -- the same head the paper
uses for optimization -- and it was trained without ever seeing Laccase-13B22, so no
target-specific retraining happens here.

Self-contained: needs only the installed `rnafm` + the example `.csv`.
Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Optimization_MPEPE.py
      PYTHONPATH=<repo-root> python mRNA-Expression-Optimization_MPEPE.py --rounds 100
"""
import argparse
import csv
import os

import torch

from rnafm.design import optimize, plot_trajectories, score_sequences
from rnafm.models import build_model
from rnafm.models.utils import interpret_ctl

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
TARGET = "pe-cls"

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--rounds", type=int, default=10,
               help="optimization rounds (default 10 for a quick demo; the paper uses 100)")
p.add_argument("--batch-size", type=int, default=16, help="candidates scored per forward")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--skip-baseline", action="store_true", help="only run the guided search")
args = p.parse_args()

# 1. MODEL -- CDS-FM backbone + the 20-fold ensemble ranker that scores candidates.
model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Ranker")
model.to(args.device).eval()

# 2. DATA -- the wild type we optimize, plus the published variants we compare against.
with open(os.path.join(EXAMPLE_DIR, "mRNA-Expression-Optimization_MPEPE.csv")) as f:
    rows = list(csv.DictReader(f))
wt = next(r for r in rows if r["role"] == "wild-type")
print(f"input CDS   : {wt['name']}  ({len(wt['sequence'])} nt = "
      f"{len(wt['sequence']) // 3} codons)")

# 3. REFERENCE -- score the wild type and the published variants. `reference_pe_cls` is
#    what the ORIGINAL run predicted for the same sequence, so this doubles as a check on
#    the library (expect agreement to ~1e-2: the reference values were saved at reduced
#    precision). `measured_expression` is the wet-lab value, and only exists for WT / L7M.
print(f"\n{'sequence':26} {'role':18} {'predicted':>10} {'published':>10} {'measured':>9}")
for r in rows:
    _, _, tok = alphabet.get_batch_converter()([(r["name"], r["sequence"])], 3)
    score, _ = score_sequences(model, TARGET, tok.numpy(), name=r["name"],
                               device=args.device, batch_size=1)
    ref = f"{float(r['reference_pe_cls']):+.4f}" if r["reference_pe_cls"] else "-"
    meas = f"{float(r['measured_expression']):+.3f}" if r["measured_expression"] else "-"
    print(f"{r['name']:26} {r['role']:18} {score[0]:>+10.4f} {ref:>10} {meas:>9}")

# 4. OPTIMIZE -- attention-guided, then the uniform baseline for comparison.
#    vocab="any": any codon may replace any codon, so the protein may change too -- the
#    heterologous-expression setting of this dataset (use "synonymous" to fix the protein).
print(f"\n--- attention-guided ({args.rounds} rounds) ---")
guided = optimize(model, alphabet, wt["sequence"], target=TARGET, rounds=args.rounds,
                  guide="attention", vocab="any", direction="max",
                  n_positions=1, n_candidates=None,      # exhaustive scan at one position
                  seed=args.seed, device=args.device, batch_size=args.batch_size,
                  name=wt["name"])

runs = {"attention-guided": guided}
if not args.skip_baseline:
    print(f"\n--- uniform baseline ({args.rounds} rounds) ---")
    runs["random (uniform)"] = optimize(
        model, alphabet, wt["sequence"], target=TARGET, rounds=args.rounds,
        guide="uniform", vocab="any", direction="max",
        n_positions=1, n_candidates=None,
        seed=args.seed, device=args.device, batch_size=args.batch_size, name=wt["name"])

# 5. WHERE DID IT MUTATE -- is the search hitting the codons the CTL itself calls
#    regulatory? Attribution (what *drives* the score) is a different signal from the
#    attention weight that steered the search, so this is a real check, not a tautology.
#    The paper scores it inside the 5' N-terminal window, where both signals concentrate:
#    of the 7 highest-attribution sites in the first 60 nt, guided mutation hit 4 and
#    random mutation 1 -- over the full 100 rounds, so expect less from a short demo.
WINDOW_NT, TOP_K = 60, 7
_, _, token = alphabet.get_batch_converter()([(wt["name"], wt["sequence"])], 3)
_, attenweight, attribution, _ = interpret_ctl(
    model, TARGET, {"description": [wt["name"]], "token": token.to(args.device)})
# attribution[0] is the cls slot, so token slot i+1 is codon i
codon_attr = attribution[1:1 + WINDOW_NT // 3].abs()
top_codons = sorted(codon_attr.topk(min(TOP_K, len(codon_attr))).indices.tolist())
share = float(attenweight[1:1 + WINDOW_NT // 3].sum() / attenweight.sum())
print(f"\nattention in the first {WINDOW_NT} nt: {share:.1%} of the total "
      f"(over {len(wt['sequence'])} nt)")
print(f"top-{TOP_K} codons by |attribution| in that window: {top_codons}")
for label, traj in runs.items():
    changed = traj.mutated_positions()
    hit = sorted(set(changed) & set(top_codons))
    in_window = [c for c in changed if c < WINDOW_NT // 3]
    print(f"  {label:18} changed {len(changed):>3} codons ({len(in_window)} in window), "
          f"{len(hit)}/{len(top_codons)} of the top-{TOP_K}: {hit}")

# 6. REPORT -- summary, trajectory plot, and the trajectory as FASTA.
print(f"\n{'run':18} {'start':>9} {'final':>9} {'gain':>9} {'codons changed':>15}")
for label, traj in runs.items():
    print(f"{label:18} {traj.start_score:>+9.4f} {traj.scores[-1]:>+9.4f} "
          f"{traj.scores[-1] - traj.start_score:>+9.4f} {traj.n_mutations:>15}")

reference = {r["role"]: float(r["reference_pe_cls"]) for r in rows
             if r["role"].startswith("published") and r["reference_pe_cls"]}
png = plot_trajectories(runs, name=f"{wt['name']}_expression-optimization", target=TARGET,
                        reference=reference)
fasta = guided.to_fasta(f"{wt['name']}_attention-guided_trajectory.fasta")
print(f"\nsaved trajectory plot  -> {png}")
print(f"saved guided trajectory -> {fasta}")
