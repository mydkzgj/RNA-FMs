# encoding: utf-8
"""HOW TO: predict RNA secondary structure with RNA-FM, straight from a sequence.

    data   : a raw RNA sequence (A/C/G/U), tokenised on the fly
    model  : build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")
    output : an (L x L) base-pairing probability map `r-ss`

RNA-FM tokenises at the nucleotide level, so -- unlike the CDS/mRNA tasks -- you can
go straight from a string with the alphabet's batch converter. Swap the dataset the
head was trained on with @: RNA-SS-Predictor@{PDB-All, PDB-TR1, RNAStralign, bpRNA}.

Run:  PYTHONPATH=<repo-root> python RNA-Secondary-Structure.py
"""
import torch
from rnafm.models import build_model

# 1. MODEL -- RNA-FM backbone + the secondary-structure head, from the HF repo.
model, alphabet = build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")
model.eval()

# 2. DATA -- a raw RNA sequence -> tokens (cls + L + eos).
sequence = "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"
_, _, tokens = alphabet.get_batch_converter()([("my_rna", sequence)])
print(f"input RNA : {len(sequence)} nt")
print(f"  tokens  : {tuple(tokens.shape)}")

# 3. OUTPUT -- an L x L base-pairing map. The head emits logits; sigmoid -> probability.
with torch.no_grad():
    out = model({"description": ["my_rna"], "token": tokens})
ss = torch.sigmoid(out["r-ss"][0])                        # (L, L), each in [0, 1]
print(f"\nsecondary-structure map: {tuple(ss.shape)}  (ss[i, j] = P(i pairs with j))")

# most likely partner for each of the first few bases
for i in range(5):
    j = int(ss[i].argmax())
    print(f"  base {i} ({sequence[i]}) most-likely partner: base {j} ({sequence[j]})  p={ss[i, j]:.2f}")
