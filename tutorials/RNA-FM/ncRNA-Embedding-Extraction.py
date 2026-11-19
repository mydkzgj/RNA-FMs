# encoding: utf-8
"""HOW TO: extract RNA-FM embeddings from a (non-coding) RNA sequence.

RNA-FM is a non-coding-RNA foundation model. For representations rather than a task
prediction, build just the *backbone* with ``build_backbone`` and read its hidden states.

    data   : ncRNA sequences (A/C/G/U), nucleotide-tokenised
    model  : build_backbone("RNA-FM")            # backbone only -> representations
    output : per-nucleotide embeddings (B, L, 640) at any layer, + a pooled per-sequence vector

Run:  PYTHONPATH=<repo-root> python ncRNA-Embedding-Extraction.py
"""
import torch
from rnafm.models.backbones import build_backbone

# 1. MODEL -- just the RNA-FM backbone (weights download from the public hub).
backbone = build_backbone("RNA-FM")
backbone.eval()
last_layer = backbone.args.layers                          # 12
print(f"RNA-FM: {last_layer} layers, embed_dim {backbone.args.embed_dim}")

# 2. DATA -- ncRNA sequences. RNA-FM tokenises at the nucleotide level (no k_mer arg).
data = [
    ("ncRNA1", "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"),
    ("ncRNA2", "GGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA"),
]
batch_converter = backbone.alphabet.get_batch_converter()
_, _, tokens = batch_converter(data)
print(f"tokens: {tuple(tokens.shape)}  (cls + nucleotides + eos, padded to longest)")

# 3. EMBEDDINGS -- ask for whichever layers you want (here: first, middle, last).
with torch.no_grad():
    out = backbone(tokens, repr_layers=[0, last_layer // 2, last_layer])
emb = out["representations"][last_layer]                   # (B, L, 640) per-nucleotide
print(f"\nper-nucleotide embeddings @layer {last_layer}: {tuple(emb.shape)}")

# a fixed-size vector per sequence (mean-pool over nucleotides) -- handy as ML features
seq_emb = emb.mean(dim=1)                                  # (B, 640)
print(f"pooled per-sequence embeddings: {tuple(seq_emb.shape)}")
