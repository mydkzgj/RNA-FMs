# encoding: utf-8
"""Protein contact head -- the ESM contact predictor, as a registered rnafm head.

It is a logistic regression on the (symmetrized, average-product-corrected) attention
maps of all layers/heads -- exactly ESM's ``ContactPredictionHead``. Registered so a
protein backbone + this head assemble the standard way:

    build_model("esm-2", heads="Protein-Contact-Predictor")   # -> results["p-contact"]

The regression weights are ESM's separate ``-contact-regression.pt`` (Linear[H*L, 1]).
"""
import torch
from torch import nn

from ..base import BaseHead
from rnafm.models.heads import (
    acquire_default_args,
    register_head,
    register_head_architecture,
    normalize_head_config,
)


def symmetrize(x):
    "Make layer symmetric in final two dimensions, used for contact prediction."
    return x + x.transpose(-1, -2)


def apc(x):
    "Average product correction, used for contact prediction."
    a1 = x.sum(-1, keepdims=True)
    a2 = x.sum(-2, keepdims=True)
    a12 = x.sum((-1, -2), keepdims=True)
    avg = a1 * a2
    avg.div_(a12)  # in-place to reduce memory
    return x - avg


@register_head("Protein-Contact", "protein-contact")
class Protein_Contact_Predictor(BaseHead):
    """logistic regression on (symmetrized + APC'd) attention maps -> contact map."""

    @staticmethod
    def add_args(parser):
        BaseHead.add_common_args(parser, default_type="pairwise")

    @classmethod
    def acquire_default_args(cls, parser=None, arch_config=None, overrides=None):
        return acquire_default_args(cls, parser=parser, arch_config=arch_config, overrides=overrides)

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        # in_features = attention_heads * layers of the (single) backbone
        ba = backbone_args[next(iter(backbone_args))] if isinstance(backbone_args, dict) else backbone_args
        self.in_features = ba.attention_heads * ba.layers
        self.regression = nn.Linear(self.in_features, 1)
        self.activation = nn.Sigmoid()

    @classmethod
    def build_head(cls, head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        downstream_args = normalize_head_config(downstream_args, backbone_args)
        target = downstream_args.get("target") or "p-contact"
        downstream_args["name"] = "protein-contact:" + target
        module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        module.downstream_arch_args = downstream_args
        return module

    def forward(self, inputs):
        fk = next(iter(inputs["attention"]))                       # single backbone
        attentions = inputs["attention"][fk]                       # B, L, H, T, T
        tokens = inputs["token"][fk] if isinstance(inputs["token"], dict) else inputs["token"]
        alphabet = self.backbone_alphabet
        if isinstance(alphabet, dict):
            alphabet = alphabet[fk.split(":")[0]]

        # remove eos + cls token attentions (ESM ContactPredictionHead)
        if getattr(alphabet, "append_eos", False):
            eos_mask = tokens.ne(alphabet.eos_idx).to(attentions)
            eos_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
            attentions = attentions * eos_mask[:, None, None, :, :]
            attentions = attentions[..., :-1, :-1]
        # Drop every leading special token, however many the alphabet prepends
        # (<cls> and/or <bos> -- see Alphabet.num_prepend_toks). Checking prepend_bos
        # alone left the <cls> row/column in and shifted every residue index by one.
        n_prepend = getattr(alphabet, "num_prepend_toks", None)
        if n_prepend is None:   # alphabet from an older pickle
            n_prepend = int(getattr(alphabet, "prepend_cls", False)) + int(getattr(alphabet, "prepend_bos", False))
        if n_prepend:
            attentions = attentions[..., n_prepend:, n_prepend:]

        bs, layers, heads, seqlen, _ = attentions.size()
        attentions = attentions.view(bs, layers * heads, seqlen, seqlen)
        attentions = attentions.to(self.regression.weight)
        attentions = apc(symmetrize(attentions))
        attentions = attentions.permute(0, 2, 3, 1)
        contacts = self.activation(self.regression(attentions).squeeze(3))   # B, T', T'
        return {"output": contacts}


@register_head_architecture("Protein-Contact", "Protein-Contact-Predictor")
def protein_contact_predictor(args):
    args.target = "p-contact"
    args.type = "pairwise"
    args.need_token = True
    args.need_logit = False
    args.need_embedding = []
    args.need_attention = ["all"]     # all layers' attention maps
    args.need_extrafeat = []
    args.pre_reduction = []
    args.pre_normalization = []
    args.dropout = []
