# encoding: utf-8
"""HOW TO: extract CDS-FM embeddings from a coding sequence.

When you want representations rather than a task prediction, build just the
*backbone* (no head) with ``build_backbone`` and read its per-layer hidden states.

    data   : coding sequences (A/C/G/U), codon-tokenised for CDS-FM (k_mer = 3)
    model  : build_backbone("CDS-FM")            # backbone only -> representations
    output : per-codon embeddings (B, L, 1280) at any layer, + a pooled per-sequence vector

Run:  PYTHONPATH=<repo-root> python mRNA-Embedding-Extraction.py
"""
import torch
from rnafm.models.backbones import build_backbone

# 1. MODEL -- just the CDS-FM backbone (weights download from the HF repo).
backbone = build_backbone("CDS-FM")
backbone.eval()
last_layer = backbone.args.layers                          # 33
print(f"CDS-FM: {last_layer} layers, embed_dim {backbone.args.embed_dim}")

# 2. DATA -- coding sequences. CDS-FM reads CODONS, so tokenise with k_mer=3.
data = [
    ("CDS1", "AUGGGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCUA"),
    ("CDS2", "AUGGCGAGUAGUGAAGACGUUAUCAAAGAAUUUAUGCGUUUUAAGGUGCGUAUGGAAGGU"),
]
batch_converter = backbone.alphabet.get_batch_converter()
_, _, tokens = batch_converter(data, 3)                    # <-- k_mer=3 -> codon tokens
print(f"tokens: {tuple(tokens.shape)}  (cls + codons)")

# 3. EMBEDDINGS -- ask for whichever layers you want (here: first, middle, last).
with torch.no_grad():
    out = backbone(tokens, repr_layers=[0, last_layer // 2, last_layer])
emb = out["representations"][last_layer]                   # (B, L, 1280) per-codon
print(f"\nper-codon embeddings @layer {last_layer}: {tuple(emb.shape)}")

# a fixed-size vector per sequence (mean-pool over codons) -- handy as ML features
seq_emb = emb.mean(dim=1)                                  # (B, 1280)
print(f"pooled per-sequence embeddings: {tuple(seq_emb.shape)}")
