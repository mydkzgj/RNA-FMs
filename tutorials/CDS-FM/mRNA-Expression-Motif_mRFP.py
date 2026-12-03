# encoding: utf-8
"""HOW TO: fold CTL attribution over a *set* of coding sequences into a weighted motif,
and read it as a sequence logo.

    data   : the mRFP expression test cohort -- 626 synonymous variants of one protein,
             678 nt each, designed as high-CAI (H, 307) and low-CAI (L, 319) at matched GC
    model  : build_model("cds-fm", heads="mRNA-Expression-Regressor")
    output : one (region, 4) weighted motif matrix per cohort, drawn as a logo
    extra  : the plain frequency motif, so you can see what the attribution adds

A single sequence's attribution (see mRNA-Expression-Regression_mRFP.py) tells you where
*that* sequence's score comes from. A motif asks the next question: across a whole
cohort, which **base at which position** the head rewards. Per position, every sequence's
attribution is placed on the base it actually carries and averaged over the whole cohort,
so a cell is

    freq(base at that position) x mean(attribution | the sequences carrying it)

A base that is rare but strongly rewarded therefore reads smaller than its effect on any
one sequence -- that is the point: the logo is a cohort statement, not a per-sequence one.

READ THE Y-AXIS AS ATTRIBUTION, NOT INFORMATION. This is not a PWM and the letter heights
are not bits. They are model attribution in the head's own units, they carry a sign, and a
letter below the axis is a base the head *penalises* at that position. Column heights do
not sum to a constant, and comparing them across models is only meaningful if those models
score on the same scale.

WHY THE FIRST 30 nt. The 5' end is where this cohort actually differs: these are
synonymous variants, so the protein is fixed and only third codon bases move -- of the
30, positions 6, 9, 12, 18, 21, 24, 27 vary in the H cohort and 6, 9, 12, 21, 30 in L,
and nothing else does. A column with one base in every sequence is a constant, not a
finding, which is why section 3 prints which positions actually vary.

Self-contained: needs only the installed `rnafm` + the two example `.csv` files.
The logo needs `logomaker` (pip install logomaker); without it the matrices still print
and are written to .csv.
Run:  PYTHONPATH=<repo-root> python mRNA-Expression-Motif_mRFP.py
      PYTHONPATH=<repo-root> python mRNA-Expression-Motif_mRFP.py --region 1 30 --limit 40
"""
import argparse
import csv
import os

import numpy as np
import torch

from rnafm.models import build_model
from rnafm.models.workflow.motif import (cohort_attention, frequency_motif,
                                         plot_motif_logo, weighted_motif)

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
COHORT_CSV = os.path.join(EXAMPLE_DIR, "mRNA-Expression-Motif_mRFP.csv")
REF_CSV = os.path.join(EXAMPLE_DIR, "mRNA-Expression-Motif_mRFP_reference-motif.csv")
BASES = ("A", "C", "G", "U")

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--region", type=int, nargs=2, default=(1, 30), metavar=("START", "END"),
               help="1-based inclusive nucleotide window (default 1 30, the published one)")
p.add_argument("--cohorts", nargs="+", default=["H", "L"], choices=["H", "L"])
p.add_argument("--limit", type=int, default=0,
               help="use only the first N sequences of each cohort -- a quick smoke run; "
                    "the reference check only holds on the full cohort")
p.add_argument("--signed", dest="signed", action="store_true", default=True)
p.add_argument("--abs", dest="signed", action="store_false",
               help="fold |attribution| instead, which drops the penalised/rewarded split")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

start, end = args.region[0] - 1, args.region[1]          # -> python half-open
region = (start, end)

# 1. MODEL -- CDS-FM backbone + the expression-regression head. The motif is built from
#    the attribution of *this* head, so it is a statement about what this head rewards.
model, _ = build_model("cds-fm", heads="mRNA-Expression-Regressor")
model.to(args.device).eval()

# 2. DATA -- the test cohort. `cohort` is the H/L label the paper splits on: the design
#    class, high vs low codon adaptation index at matched GC (0.502 vs 0.504), read off
#    the `header`. It is a design label, not a measurement -- but it tracks the wet lab,
#    mean `measured_expression` 37,044 (H) against 19,994 (L).
with open(COHORT_CSV) as f:
    rows = list(csv.DictReader(f))
print(f"cohort file : {len(rows)} CDSs, "
      f"lengths {sorted({len(r['sequence']) for r in rows})}")
print(f"region      : {args.region[0]}-{args.region[1]} nt "
      f"({end - start} positions, codons {start // 3 + 1}-{(end + 2) // 3})")

# 3. BUILD THE MOTIF -- one forward *and* backward pass per sequence, so this is
#    len(cohort) times a single attribute() call. Both cohorts, not just the one we
#    expect to be interesting.
#    `model.motif(seqs, region=region)` is the one-line form and returns the same matrix
#    (plus the cohort-mean attention weight); the loop is spelled out here so a 600-call
#    run reports progress and so the frequency motif of section 5 shares the cohort.
matrices, freqs, attentions = {}, {}, {}      # attention: the cohort mean, for the logo
for kind in args.cohorts:
    cohort = [r for r in rows if r["cohort"] == kind]
    if args.limit:
        cohort = cohort[:args.limit]
    seqs = [r["sequence"] for r in cohort]
    measured = [float(r["measured_expression"]) for r in cohort]
    varying = [i for i in range(end - start)
               if len({s[start:end][i] for s in seqs}) > 1]
    print(f"\n--- cohort {kind}: {len(seqs)} CDSs, "
          f"{len({s[start:end] for s in seqs})} distinct windows, "
          f"mean measured expression {np.mean(measured):,.0f} ---")
    print(f"varying positions in the window: {[v + args.region[0] for v in varying]}")

    attributions, weights = [], []
    for index, seq in enumerate(seqs):
        _, attenweight, attribution, _ = model.attribute(seq, name=f"{kind}{index}")
        attributions.append(attribution)
        weights.append(attenweight)
        if (index + 1) % 50 == 0:
            print(f"  attributed {index + 1}/{len(seqs)}", flush=True)

    matrices[kind] = weighted_motif(seqs, attributions, region=region,
                                    per_codon=True, signed=args.signed)
    freqs[kind] = frequency_motif(seqs, region=region)
    # where the head *looks*, averaged over the cohort -- a different signal from
    # attribution (what drives the score), drawn as its own track over the logo, beside
    # the net-attribution track. Reading the two together is the point: at codons the
    # head attends to, the net can be either sign, and in cohort L codon 8 is the case
    # where it looks hard (0.105) and what it finds costs it (-0.111).
    attentions[kind] = cohort_attention(seqs, weights, region=region, per_codon=True)
    m = matrices[kind]
    print(f"  motif {m.shape}  range [{m.min():+.4e}, {m.max():+.4e}]  "
          f"column sums [{m.sum(1).min():+.4e}, {m.sum(1).max():+.4e}]")

# 4. CHECK AGAINST THE PUBLISHED MOTIF -- the same matrix built from the reference
#    engine's own attribution dump for this cohort (Fig. 3). Only meaningful on the full
#    cohort with the default region, so it is skipped otherwise rather than faked.
#    Expect ~5e-09, not 0. The fold itself is exact; the attribution underneath comes from
#    a separate fp32 backward pass, which agrees with the dump to ~1.3e-07 per codon
#    (correlation 1.00000 over all 227 slots), and averaging that over 300 sequences
#    cancels most of it -- measured 5.49e-09 (H) and 6.71e-09 (L). Only the motif *math*
#    is bit-for-bit, and that is checked against the figure scripts' own arithmetic.
ref = {}
with open(REF_CSV) as f:
    for r in csv.DictReader(f):
        ref.setdefault(r["cohort"], []).append([float(r[b]) for b in BASES])
comparable = (not args.limit and args.signed and region == (0, 30))
if comparable:
    print(f"\n{'cohort':8}{'max|mine - published|':>24}{'corr':>10}")
    for kind in args.cohorts:
        a, b = matrices[kind], np.asarray(ref[kind])
        print(f"{kind:8}{np.abs(a - b).max():>24.2e}"
              f"{np.corrcoef(a.ravel(), b.ravel())[0, 1]:>10.5f}")
else:
    print("\npublished-motif check skipped: it holds only for the full cohort, "
          "--signed, region 1-30")

# 5. WHAT DOES THE ATTRIBUTION ADD -- the frequency motif is the same cohort with the
#    attribution set to 1, i.e. a plain PWM. A column every sequence shares is identical
#    in the two and says nothing, and in this cohort those columns also carry the largest
#    cells -- so ranking cells by |attribution| alone would just rediscover the invariant
#    part of the protein. The table below is therefore restricted to the positions that
#    actually vary; the constant columns are summarised on one line after it.
for kind in args.cohorts:
    m, fr = matrices[kind], freqs[kind]
    varying = [i for i in range(m.shape[0]) if (fr[i] > 0).sum() > 1]
    print(f"\ncohort {kind}: the varying positions, by |attribution|")
    print(f"{'pos':>5}{'base':>6}{'freq':>9}{'attribution':>14}"
          f"{'per carrier':>14}")
    cells = sorted(((abs(m[i, j]), i, j) for i in varying for j in range(4)
                    if fr[i, j] > 0), reverse=True)
    for _, i, j in cells[:6]:
        print(f"{i + args.region[0]:>5}{BASES[j]:>6}{fr[i, j]:>9.3f}"
              f"{m[i, j]:>+14.4e}{m[i, j] / fr[i, j]:>+14.4e}")
    const = [i for i in range(m.shape[0]) if i not in varying]
    peak = max(const, key=lambda i: abs(m[i].sum())) if const else None
    print(f"  {len(const)} constant columns (identical in every sequence, so the same in "
          f"the frequency motif)" + (f"; largest at position {peak + args.region[0]}, "
          f"{m[peak].sum():+.4e}" if peak is not None else ""))

# 6. REPORT -- the matrices as .csv (always) and the logo (if logomaker is installed).
for kind in args.cohorts:
    out = f"mRFP_motif_{kind}_{args.region[0]}-{args.region[1]}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position"] + list(BASES) + ["attention"])
        for i, row in enumerate(matrices[kind]):
            w.writerow([i + args.region[0]] + [f"{v:.12g}" for v in row]
                       + [f"{attentions[kind][i]:.12g}"])
    print(f"\nsaved motif matrix -> {out}")
    try:
        pdf = plot_motif_logo(matrices[kind], attention=attentions[kind],
                              region_start=args.region[0],
                              name=f"mRFP_{kind}_{args.region[0]}-{args.region[1]}")
        print(f"saved sequence logo -> {pdf}")
    except ImportError as exc:
        print(f"logo skipped: {exc}")
