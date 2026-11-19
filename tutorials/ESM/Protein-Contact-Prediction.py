# encoding: utf-8
"""HOW TO: predict protein residue-residue contacts with ESM-2, from a sequence.

    data   : a raw protein sequence, tokenised on the fly
    model  : build_model("esm-2", heads="Protein-Contact-Predictor")
    output : an (L x L) contact probability map `p-contact`

The ESM protein backbones come from the public fair-esm hub, wired through the same
build_backbone + build_head path as everything else. Swap the backbone freely:
"esm-2" (650M), "esm-2-3b" (3B), or "esm-1b".

Run:  PYTHONPATH=<repo-root> python Protein-Contact-Prediction.py
"""
import torch
from rnafm.models import build_model

# 1. MODEL -- ESM-2 backbone (fair-esm hub) + the contact head (its logistic
#    regression on attention maps), from the HF repo.
model, alphabet = build_model("esm-2", heads="Protein-Contact-Predictor")
model.eval()

# 2. DATA -- a raw protein sequence -> tokens (cls + L + eos).
sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
_, _, tokens = alphabet.get_batch_converter()([("my_protein", sequence)])
print(f"input protein : {len(sequence)} residues")
print(f"  tokens      : {tuple(tokens.shape)}")

# 3. OUTPUT -- an L x L symmetric contact probability map.
with torch.no_grad():
    out = model({"description": ["my_protein"], "token": tokens})
contacts = out["p-contact"][0]                            # (L, L)
print(f"\ncontact map: {tuple(contacts.shape)}  (contacts[i, j] = P(residue i contacts j))")

# strongest predicted long-range contacts (|i - j| > 5)
L = contacts.shape[0]
pairs = [(float(contacts[i, j]), i, j) for i in range(L) for j in range(i + 6, L)]
pairs.sort(reverse=True)
print("top-5 long-range contacts (i, j, p):")
for p, i, j in pairs[:5]:
    print(f"  ({i:3d}, {j:3d})  p={p:.2f}")
