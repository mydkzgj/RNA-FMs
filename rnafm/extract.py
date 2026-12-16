# encoding: utf-8
"""Extract embeddings for every sequence in a FASTA file.

The library equivalent of the old ``redevelop/launch/predict.py --config_file=...``
route: same inputs, same ``.npy`` outputs, no YAML. Everything it needs comes off the
backbone itself -- the tokenisation width (``k_mer``), how many special tokens sit in
front of a sequence (``Alphabet.num_prepend_toks``) and the layer count.

    python -m rnafm.extract --fasta seqs.fasta --model RNA-FM --out results/
    python -m rnafm.extract --fasta cds.fasta  --model CDS-FM --out results/

``--format raw`` (default) writes one ``(L, E)`` array per sequence, special tokens
stripped; ``mean`` pools it to ``(E,)``; ``cls`` keeps the leading ``<cls>`` vector.
Two input constraints are checked before anything is loaded onto the GPU, and the
offending records are named rather than discovered inside a reshape: a codon model
(CDS-FM) needs every sequence codon-aligned, and a model with learned positional
embeddings (RNA-FM) caps sequence length at 1022.
"""
import argparse
import os
import sys

import numpy as np
import torch

from rnafm.data import FastaBatchedDataset
from rnafm.models.backbones import build_backbone
from rnafm.models.layers.modules import LearnedPositionalEmbedding


def positional_capacity(backbone):
    """How many tokens the positional embeddings can address, or None if unbounded.

    Only the ESM-1b-shaped cores (RNA-FM) carry a *learned* table and therefore a hard
    ceiling; the ESM-2-shaped ones (CDS-FM) use rotary embeddings, which have none. Read
    it off the module rather than off ``args.max_positions``, which is stale on the
    rotary path -- CDS-FM reports 512 there and happily runs three times that.
    """
    caps = [m.max_positions for m in backbone.modules()
            if isinstance(m, LearnedPositionalEmbedding)]
    return min(caps) if caps else None


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m rnafm.extract",
        description="Extract per-token embeddings for a FASTA file.",
    )
    p.add_argument("--fasta", required=True, help="input FASTA")
    p.add_argument("--model", default="RNA-FM",
                   help="backbone name, e.g. RNA-FM or CDS-FM (default: RNA-FM)")
    p.add_argument("--out", required=True, help="directory for the .npy files")
    p.add_argument("--layer", type=int, default=None,
                   help="which hidden layer to read (default: the last one)")
    p.add_argument("--format", default="raw", choices=["raw", "mean", "cls"],
                   help="raw: (L, E) per token; mean: (E,) pooled; cls: (E,) leading token")
    p.add_argument("--toks-per-batch", type=int, default=4096,
                   help="batching budget in tokens (default: 4096)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    backbone = build_backbone(args.model)
    backbone.eval().to(args.device)
    alphabet = backbone.alphabet
    k = int(getattr(backbone.args, "k_mer", 1))
    layer = args.layer if args.layer is not None else int(backbone.args.layers)
    n_prepend = alphabet.num_prepend_toks
    print(f"{args.model}: {backbone.args.layers} layers, embed_dim "
          f"{backbone.args.embed_dim}, k_mer {k}, reading layer {layer}")

    dataset = FastaBatchedDataset.from_file(args.fasta)
    if k > 1:
        bad = [(lab, len(seq)) for lab, seq in zip(dataset.sequence_labels,
                                                   dataset.sequence_strs)
               if len(seq) % k]
        if bad:
            for lab, n in bad:
                print(f"  {lab}: length {n} is not a multiple of {k}", file=sys.stderr)
            raise SystemExit(
                f"{args.model} reads {k}-mers, so every sequence must be {k}-aligned; "
                f"{len(bad)} of {len(dataset)} " + ("is" if len(bad) == 1 else "are")
                + " not."
            )

    max_seq_toks = positional_capacity(backbone)
    if max_seq_toks is not None:
        limit = max_seq_toks - n_prepend - alphabet.num_append_toks
        over = [(lab, len(seq)) for lab, seq in zip(dataset.sequence_labels,
                                                    dataset.sequence_strs)
                if len(seq) // k > limit]
        if over:
            for lab, n in over:
                print(f"  {lab}: {n} is over the {limit * k}-long limit", file=sys.stderr)
            raise SystemExit(
                f"{args.model} has learned positional embeddings for {max_seq_toks} "
                f"tokens, {n_prepend + alphabet.num_append_toks} of which the special "
                f"tokens take, so a sequence can be at most {limit * k} long; "
                f"{len(over)} of {len(dataset)} " + ("is" if len(over) == 1 else "are")
                + " longer."
            )

    batches = dataset.get_batch_indices(
        args.toks_per_batch, extra_toks_per_seq=n_prepend + alphabet.num_append_toks
    )
    converter = alphabet.get_batch_converter()
    os.makedirs(args.out, exist_ok=True)

    written = 0
    for batch_idx, indices in enumerate(batches, 1):
        raw = [dataset[i] for i in indices]
        labels, _, tokens = converter(raw, k)
        with torch.no_grad():
            out = backbone(tokens.to(args.device), repr_layers=[layer])
        reps = out["representations"][layer].to("cpu")       # (B, L, E)

        for i, (label, seq) in enumerate(raw):
            if args.format == "cls":
                vec = reps[i, 0]
            else:
                vec = reps[i, n_prepend:n_prepend + len(seq) // k]
                if args.format == "mean":
                    vec = vec.mean(dim=0)
            name = label.replace(" ", "_")
            np.save(os.path.join(args.out, name), vec.numpy())
            written += 1
        print(f"  batch {batch_idx}/{len(batches)}: {len(raw)} sequences, "
              f"tokens {tuple(tokens.shape)}")

    print(f"wrote {written} .npy files to {args.out}")


if __name__ == "__main__":
    main()
