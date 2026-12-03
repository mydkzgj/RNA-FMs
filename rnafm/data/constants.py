# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# fmt: off
proteinseq_toks = {
    'toks': ['L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M', 'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-']
}
# fmt: on

# rna
rnaseq_toks = {
    'toks': ['A', 'C', 'G', 'U', 'R', 'Y', 'K', 'M', 'S', 'W', 'B', 'D', 'H', 'V', 'N', '-']
}


# rna-3mer
rnaseq_3mer_toks = {
    'toks': [
        "GAG", "AAG", "GAA", "CUG", "CAG", "GAU", "AAA", "GUG",
        "GAC", "AUG", "GCC", "AAC", "GCU", "AAU", "AUC", "UUC",
        "GGA", "AUU", "GGC", "UUU", "CCA", "AGC", "GCA", "UCU",
        "CUC", "ACC", "CAA", "CCU", "UCC", "ACA", "UUG", "GUU",
        "CUU", "UAC", "ACU", "CCC", "UCA", "GUC", "GGU", "CAC",
        "AGU", "UAU", "AGA", "CAU", "GGG", "UGG", "UGC", "AGG",
        "UGU", "AUA", "CGC", "UUA", "GCG", "CGG", "CCG", "GUA",
        "CUA", "ACG", "UCG", "CGA", "CGU", "UGA", "UAA", "UAG",
    ]
}

# table=1  Standard genetic code
# https://en.wikipedia.org/wiki/DNA_and_RNA_codon_tables#Standard_RNA_codon_table
cds2protein = {
    "GAG": "E",
    "AAG": "K",
    "GAA": "E",
    "CUG": "L",
    "CAG": "Q",
    "GAU": "D",
    "AAA": "K",
    "GUG": "V",
    "GAC": "D",
    "AUG": "M",
    "GCC": "A",
    "AAC": "N",
    "GCU": "A",
    "AAU": "N",
    "AUC": "I",
    "UUC": "F",
    "GGA": "G",
    "AUU": "I",
    "GGC": "G",
    "UUU": "F",
    "CCA": "P",
    "AGC": "S",
    "GCA": "A",
    "UCU": "S",
    "CUC": "L",
    "ACC": "T",
    "CAA": "Q",
    "CCU": "P",
    "UCC": "S",
    "ACA": "T",
    "UUG": "L",
    "GUU": "V",
    "CUU": "L",
    "UAC": "Y",
    "ACU": "T",
    "CCC": "P",
    "UCA": "S",
    "GUC": "V",
    "GGU": "G",
    "CAC": "H",
    "AGU": "S",
    "UAU": "Y",
    "AGA": "R",
    "CAU": "H",
    "GGG": "G",
    "UGG": "W",
    "UGC": "C",
    "AGG": "R",
    "UGU": "C",
    "AUA": "I",
    "CGC": "R",
    "UUA": "L",
    "GCG": "A",
    "CGG": "R",
    "CCG": "P",
    "GUA": "V",
    "CUA": "L",
    "ACG": "T",
    "UCG": "S",
    "CGA": "R",
    "CGU": "R",
    "UGA": "</s>",
    "UAA": "</s>",
    "UAG": "</s>",
}

