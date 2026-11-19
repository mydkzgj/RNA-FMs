# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""


from torch import nn
import torch
from ..base import BaseHead, EnsembleDownstreamStreamModule
from ...layers.compact_transformer import CompactLayerNorm, SeqwiseEmbedding
from rnafm.models.heads import (
    acquire_default_args,
    register_head,
    register_head_architecture,
    normalize_head_config,
)


@register_head("SeqLike-SeqWise", "seq-like")
class SeqLike_SeqWise_Predictor(BaseHead):
    """
    SeqLike_EleWise_Predictor refers to the model whose input is sequence-like. It involves one key:
    1.How to process seq-like embedding
    In this module, we don't need to do any pre-processing regarding the embeddings, because they are naturally seq-like
    therefore, we only need specify 'processing' (proj) options in the calling name.

    When use seqlike input, we usually use 1D-CNN or other RNNs, and attention to process them.
    Beside, sometimes we should alos combine them with extra seq-level features.
    Therefore, we have pre_proj_type and proj_type:
    1. pre_proj_type is for mapping element-wise embedding to sequence-wise embedding;
    2. proj works after concat converted embedding and extra features
    3. post proj
    """

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                 pre_proj_type="ctl", proj_type="linear", post_proj_type="none", num_classes=2,):
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        self.pre_proj_type = pre_proj_type
        self.proj_type = proj_type
        self.post_proj_type = post_proj_type
        self.num_classes = num_classes

        # 0.hyper parameters
        self.pre_input_dim = self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["elewise"]
        if self.fuse_dim["ds_extra"]["seqwise"] != 0 and self.proj_type == "none" and "ctl" not in self.pre_proj_type:
            raise Exception("We can not use 'none' as proj because we have extra seqwise features ")
        elif self.fuse_dim["ds_extra"]["seqwise"] != 0 or self.proj_type != "none":
            self.pre_output_dim = self.pre_input_dim  # 64
        else:
            self.pre_output_dim = self.num_classes

        if self.fuse_dim["ds_extra"]["seqwise"] != 0 and "ctl" in self.pre_proj_type:  # this can handle seq-wise feature at the same time
            # encode seqwise features as embedding with the same dim with elewise embedding
            self.seqwise_embed = SeqwiseEmbedding(self.fuse_dim["ds_extra"]["seqwise"], self.pre_input_dim)
            # self.seqwise_embed = nn.Sequential(
            #     nn.Linear(self.fuse_dim["ds_extra"]["seqwise"], self.pre_input_dim, bias=False),
            #     #nn.GELU(),
            #     CompactLayerNorm(self.pre_input_dim),
            #     #nn.LayerNorm(self.pre_input_dim, elementwise_affine=False),
            # )
            #self.seqwise_embed = None
            seqwise_fuse_dim = 0 #self.fuse_dim["ds_extra"]["seqwise"]  # self.pre_input_dim # 0 #self.fuse_dim["ds_extra"]["seqwise"] #0
        else:
            seqwise_fuse_dim = self.fuse_dim["ds_extra"]["seqwise"]

        self.input_dim = self.pre_output_dim + seqwise_fuse_dim

        # phase 1: elewise to seqwise
        pre_dropout = 0 if "pre" not in downstream_args["dropout"] else downstream_args["dropout"]["pre"]
        if self.pre_proj_type == "cnn":
            self.pre_proj = self.create_cnn("1d", self.pre_input_dim, self.pre_output_dim, hidden_dim=64, kernal_size=3, num_hidden_blocks=12,
                                            pooling="avg")
        elif self.pre_proj_type == "cnn-in":
            self.pre_proj = self.create_cnn("1d", self.pre_input_dim, self.pre_output_dim, hidden_dim=64, kernal_size=3, num_hidden_blocks=16,
                                            pooling="avg", norm=nn.InstanceNorm1d)
        elif "ctl" in self.pre_proj_type:  # compact multi-head attention
            skip_connect = True if self.pre_proj_type.startswith("rctl") else False
            ffn_type = "single"
            head_dim = 64
            # assert self.pre_input_dim % head_dim == 0
            num_heads = self.pre_input_dim // head_dim
            #num_heads, head_dim = 1, self.pre_input_dim

            if self.proj_type == "none":
                # head_dim = self.pre_input_dim  # self.pre_input_dim
                ctl_out_dim = self.num_classes
            else:
                # head_dim = self.pre_output_dim  # self.pre_input_dim
                ctl_out_dim = 0

            if "-" in self.pre_proj_type:
                sub_infos = self.pre_proj_type.split("-")
                for sub_info in sub_infos[1:]:
                    if sub_info.startswith("d"):
                        head_dim = int(sub_info.replace("d", ""))
                        self.input_dim = head_dim * num_heads
                    elif sub_info.startswith("h"):
                        num_heads = int(sub_info.replace("h", ""))
                        self.input_dim = head_dim * num_heads
                        # self.input_dim *= num_heads
                    elif sub_info.startswith("c"):
                        ctl_out_dim = int(sub_info.replace("c", ""))
                        self.input_dim = num_classes + self.fuse_dim["ds_extra"]["seqwise"]
                    # elif sub_info.startswith("e"):
                    #     num_heads_ratio = int(sub_info.replace("e", ""))
                    #     num_heads = num_heads_ratio * num_heads
                    elif sub_info == "s":
                        ffn_type = "single"
                    elif sub_info == "m":
                        ffn_type = "multiple"
                    elif sub_info == "moe":
                        ffn_type = "moe"

            self.pre_proj = self.create_compact_transformer_layer(
                self.pre_input_dim,
                head_dim=head_dim,
                num_heads=num_heads,
                out_dim=ctl_out_dim,
                drop_rate=pre_dropout,
                skip_connect=skip_connect,
                ffn_type=ffn_type,
                out_type="seqwise",
            )

        elif self.pre_proj_type == "none":
            self.pre_proj = None

        # phase 2: process seq-wise
        main_dropout = 0 if "main" not in downstream_args["dropout"] else downstream_args["dropout"]["main"]
        if self.proj_type.startswith("linear"):
            self.proj = self.create_linear(self.input_dim, self.num_classes, drop=main_dropout)
        elif self.proj_type.startswith("mlp-ln"):
            self.proj = self.create_mlp(self.input_dim, self.num_classes, hidden_dim=128, drop=main_dropout, head_type="mlp-ln") # self.input_dim
        elif self.proj_type.startswith("mlp"):
            self.proj = self.create_mlp(self.input_dim, self.num_classes, self.input_dim, drop=main_dropout, head_type="mlp")
        elif self.proj_type == "none":
            self.proj = None

        # phase 3: post process
        if self.post_proj_type == "sigmoid":
            self.post_proj = nn.Sigmoid()
        elif self.post_proj_type == "tanh":
            self.post_proj = nn.Tanh()
        elif self.post_proj_type == "relu":
            self.post_proj = nn.ReLU()
        elif self.post_proj_type == "gelu":
            self.post_proj = nn.GELU()
        elif self.post_proj_type == "mean":
            self.post_proj = None
        elif self.post_proj_type == "none":
            self.post_proj = None

    def forward(self, inputs):
        #tokens = inputs["token"]
        if "ctl" in self.pre_proj_type:
            embed_preprocess = "none"
        elif "cnn" in self.pre_proj_type:
            embed_preprocess = "strip"
        else:
            embed_preprocess = self.pre_proj_type

        fused_input = self.fuse_input(inputs, embed_preprocess=embed_preprocess, combine="concat")
        fused_sw_input = fused_input["seqwise"]
        fused_ew_input = fused_input["elewise"]

        # 1.pre proj
        if fused_ew_input is not None:
            if "ctl" in self.pre_proj_type:
                select_token_key = self.backbone_args["combination"].name if "combination" in self.backbone_args else \
                list(self.backbone_args.keys())[0]
                for forward_key in inputs["token"].keys():
                    model_key, input_name = forward_key.split(":")
                    if model_key != select_token_key:
                        continue
                    tokens = inputs["token"][forward_key]
                    alphabet = self.backbone_alphabet[model_key]
                    if model_key == "mRNA" or model_key.startswith("mRNA_"): # == "mRNA-p" or model_key == "mRNA-a" or model_key == "mRNA-a-p":
                        # version 1
                        # atten_masks = []
                        # for index, g in enumerate(inputs["group"]):
                        #     token = tokens[index]
                        #     if g in ["UTR (5') variants"]:
                        #         atten_masks.append((token == 5) | (token == alphabet.cls_idx))
                        #     elif g in ["CDS (Nluc) variants", "CDS (eGFP) variants", "CDS (MEV) variants"]:
                        #         atten_masks.append((token == 6) | (token == alphabet.cls_idx))
                        #     elif g in ["UTR (3') variants"]:
                        #         atten_masks.append((token == 7) | (token == alphabet.cls_idx))
                        #     elif g in ["hHBB Nluc", "hHBB NlucP"]:
                        #         atten_masks.append(token != alphabet.padding_idx)
                        #     elif g in ["UTR (5'/3') variants"]:
                        #         atten_masks.append((token == 5) | (token == 7) | (token == alphabet.cls_idx))
                        # atten_mask = torch.stack(atten_masks, dim=0)

                        # version 2
                        # atten_mask = torch.stack([
                        #     # tokens != alphabet.padding_idx,
                        #     (tokens == 5) * 1.0 + (tokens == 6) * 0.1 + (tokens == 7) * 0.1,
                        #     (tokens == 5) * 0.1 + (tokens == 6) * 1.0 + (tokens == 7) * 0.1,
                        #     (tokens == 5) * 0.1 + (tokens == 6) * 0.1 + (tokens == 7) * 1.0,
                        # ], dim=1)

                        # version 3 # 3.1 no cls.  # 3.2. with all token
                        # atten_mask = torch.stack([
                        #     #tokens != alphabet.padding_idx,
                        #     #(tokens == 5) | (tokens == 6) | (tokens == alphabet.cls_idx),
                        #     #(tokens == 5) | (tokens == 7) | (tokens == alphabet.cls_idx),
                        #     #(tokens == 6) | (tokens == 7) | (tokens == alphabet.cls_idx),
                        #     (tokens == 5) | (tokens == alphabet.cls_idx),
                        #     (tokens == 6) | (tokens == alphabet.cls_idx),
                        #     (tokens == 7) | (tokens == alphabet.cls_idx),
                        # ], dim=1)
                        # The released mRNA-FMs heads were trained/evaluated with the plain
                        # padding mask (their combination was named "mRNA-a", which bypassed
                        # this special branch). Use the same simple mask to reproduce them
                        # exactly; the stacked region-masks below were an experimental variant.
                        atten_mask = tokens != alphabet.padding_idx
                        # atten_mask = torch.stack([
                        #     tokens != alphabet.padding_idx,
                        #     (tokens == 5) | (tokens == alphabet.cls_idx),
                        #     (tokens == 6) | (tokens == alphabet.cls_idx),
                        #     (tokens == 7) | (tokens == alphabet.cls_idx),
                        # ], dim=1)
                        # version 4
                        # if "amask" in inputs:
                        #     atten_mask = torch.stack([
                        #         # tokens != alphabet.padding_idx,
                        #         # (tokens == 5) | (tokens == 6) | (tokens == alphabet.cls_idx),
                        #         # (tokens == 5) | (tokens == 7) | (tokens == alphabet.cls_idx),
                        #         # (tokens == 6) | (tokens == 7) | (tokens == alphabet.cls_idx),
                        #         (tokens == 5) | (tokens == alphabet.cls_idx),
                        #         (tokens == 6) | (tokens == alphabet.cls_idx), # cds
                        #         (tokens == 7) | (tokens == alphabet.cls_idx),
                        #     ], dim=1)
                        #     amask = torch.cat([torch.ones_like(inputs["amask"][:, 0:1]), inputs["amask"]], dim=1) != 0
                        #     atten_mask = atten_mask & amask.unsqueeze(1)

                        # version 5 # require alignment
                        # if "amask" in inputs:
                        #     amask = torch.cat([torch.ones_like(inputs["amask"][:, 0:1]), inputs["amask"]], dim=1) != 0
                        #     atten_mask = (tokens != alphabet.padding_idx) &  amask
                    else:
                        atten_mask = tokens != alphabet.padding_idx
                    #atten_mask = tokens != alphabet.padding_idx
                    break

                if fused_sw_input is not None:  # and self.proj_type == "none":
                    fused_sw_cls = self.seqwise_embed(fused_sw_input)  # .unsque
                    if isinstance(fused_sw_cls, tuple):
                        fused_ew_input[:, :, 0] = fused_sw_cls[0]
                    else:
                        fused_ew_input[:, :, 0] = fused_sw_cls  # fused_ew_input[:, :, 0] + fused_sw_cls
                else:
                    fused_sw_cls = None

                results = self.pre_proj(fused_ew_input.permute((0, 2, 1)), atten_mask)
                ew2sw_output = results["output"]
                atten_weight = results["atten_weight"]

                # if fused_sw_cls is not None:
                # pass
                # ew2sw_output = ew2sw_output + fused_sw_cls
                # ew2sw_output = torch.cat([ew2sw_output, fused_sw_cls], dim=1)
            else:
                ew2sw_output = self.pre_proj(fused_ew_input).squeeze(dim=-1)

            if fused_sw_input is not None and "ctl" not in self.pre_proj_type:
                fused_sw_input = torch.cat([ew2sw_output, fused_sw_input], dim=1)
            else:
                fused_sw_input = ew2sw_output

        # 2. main proj
        # features: B x C
        if self.proj_type.startswith("linear") or self.proj_type.startswith("mlp"):
            output = self.proj(fused_sw_input)
        elif self.proj_type == "none":
            output = fused_sw_input

        # 3.post proj
        if self.post_proj_type == "mean":
            output = torch.mean(output, dim=1, keepdim=True)
        elif self.post_proj_type != "none":
            output = self.post_proj(output)

        if len(output.shape) >= 2:
            output = torch.squeeze(output, dim=1)   # B, C, ...

        if "ctl" in self.pre_proj_type:
            return {"output": output, "attenweight": atten_weight}
        else:
            return output   # B, (C), L, L

    _SPEC_FIELDS = ("pre_proj_type", "proj_type", "post_proj_type", "num_classes")

    @staticmethod
    def add_args(parser):
        BaseHead.add_common_args(parser, default_type="seqwise")
        # seq-like architecture-specific fields
        parser.add_argument("--pre-proj-type", dest="pre_proj_type", default="ctl")
        parser.add_argument("--proj-type", dest="proj_type", default="linear")
        parser.add_argument("--post-proj-type", dest="post_proj_type", default="none")
        parser.add_argument("--num-classes", dest="num_classes", type=int, default=2)
        parser.add_argument("--num-folds", dest="num_folds", type=int, default=1)  # k-fold ensemble

    @classmethod
    def acquire_default_args(cls, parser=None, arch_config=None, overrides=None):
        return acquire_default_args(cls, parser=parser, arch_config=arch_config, overrides=overrides)

    @staticmethod
    def _canonical_name(spec):
        return "seq-like_{pre_proj_type}_{proj_type}_{post_proj_type}_{num_classes}".format(**spec)

    @classmethod
    def build_head(cls, head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        downstream_args = normalize_head_config(downstream_args, backbone_args)
        num_folds = int(downstream_args.get("num_folds", 1) or 1)
        name = downstream_args.get("name")
        if name:
            # config-sugar: architecture packed in the name (may carry #ensemble-N)
            core = name.split(":", 1)[0]
            target = name.split(":", 1)[1] if ":" in name else (downstream_args.get("target") or "target")
            if "#ensemble-" in core:
                core, nf = core.split("#ensemble-")
                num_folds = int(nf)
            _, *vals = core.split("_")
            spec = dict(zip(cls._SPEC_FIELDS, vals))
            spec["num_classes"] = int(spec["num_classes"])
        else:
            # preferred: structured fields are the source of truth
            spec = {f: downstream_args.get(f) for f in cls._SPEC_FIELDS}
            spec["num_classes"] = int(spec["num_classes"])
            target = downstream_args.get("target") or "target"
        ens = "#ensemble-{}".format(num_folds) if num_folds > 1 else ""
        downstream_args["name"] = cls._canonical_name(spec) + ens + ":" + target
        if num_folds > 1:
            folds = {
                str(i): cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap, **spec)
                for i in range(num_folds)
            }
            module = EnsembleDownstreamStreamModule(
                folds, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
            )
        else:
            module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap, **spec)
        module.downstream_arch_args = downstream_args
        return module

    @classmethod
    def create_module_with_name(cls, module_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        try:
            _, pre_proj_type, proj_type, post_proj_type, num_class = module_name.split("_")
        except:
            _, pre_proj_type, proj_type, num_class = module_name.split("_")  # for compatibility
            post_proj_type = "none"
        num_class = int(num_class)
        module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                     pre_proj_type=pre_proj_type, proj_type=proj_type, post_proj_type=post_proj_type,
                     num_classes=num_class)
        return module


# ---------------------------------------------------------------------------
# CDS-FM mRNA-expression heads (ctl compact-attention + k-fold ensemble).
# arch name = ckpt file's <arch> field; one config per role, differing in
# target + ensemble fold count. need_embedding=[-1] (last layer, 1280).
# ---------------------------------------------------------------------------
@register_head_architecture("SeqLike-SeqWise", "mRNA-Expression-Classifier")
def expression_classifier(args):
    args.target = "pe-cls"
    args.pre_proj_type = "ctl-s"
    args.proj_type = "none"
    args.post_proj_type = "none"
    args.num_classes = 1
    args.num_folds = 10
    args.type = "seqwise"
    args.need_token = True
    args.need_logit = False
    args.need_embedding = [-1]
    args.need_attention = []
    args.need_extrafeat = []
    args.pre_reduction = []
    args.pre_normalization = []
    args.dropout = []


@register_head_architecture("SeqLike-SeqWise", "mRNA-Expression-Regressor")
def expression_regressor(args):
    expression_classifier(args)
    args.target = "pe"


@register_head_architecture("SeqLike-SeqWise", "mRNA-Expression-Ranker")
def expression_ranker(args):
    expression_classifier(args)
    args.num_folds = 20


# mRNA-FMs (combined backbone) degradation / ribosome-load heads -- same seq-like ctl
# ensemble arch as Expression; only the target differs (input dim auto-derived = 2560).
@register_head_architecture("SeqLike-SeqWise", "mRNA-Deg-Cell-Predictor")
def deg_cell_predictor(args):
    expression_classifier(args)
    args.target = "r-deg-cell"


@register_head_architecture("SeqLike-SeqWise", "mRNA-Deg-Solu-Predictor")
def deg_solu_predictor(args):
    expression_classifier(args)
    args.target = "r-deg-solu"


@register_head_architecture("SeqLike-SeqWise", "mRNA-RBL-Cell-Predictor")
def rbl_cell_predictor(args):
    expression_classifier(args)
    args.target = "r-rbl-cell"


# ---------------------------------------------------------------------------
# CDS-FM iCodon mRNA-stability head (r-mrs). Differs from the expression heads:
#   * SINGLE model (no cross-fold ensemble; num_folds=1)
#   * ctl-m  = compact-attention with a *multiple*-layer FFN
#   * sample-level extra features (species/cell_type/datatype + utr/cds len),
#     fused at the cls position via seqwise_embed. arch name matches the
#     reference DOWNSTREAM_NAME "seq-like_ctl-m_none_none_1:r-mrs".
# ---------------------------------------------------------------------------
@register_head_architecture("SeqLike-SeqWise", "mRNA-Stability-Predictor")
def stability_predictor(args):
    args.target = "r-mrs"
    args.pre_proj_type = "ctl-m"
    args.proj_type = "none"
    args.post_proj_type = "none"
    args.num_classes = 1
    args.num_folds = 1
    args.type = "seqwise"
    args.need_token = True
    args.need_logit = False
    args.need_embedding = [-1]
    args.need_attention = []
    args.need_extrafeat = ["species:S4", "cell_type:S6", "datatype:S4",
                           "utrlenlog:S1", "cdslenlog:S1"]
    args.pre_reduction = []
    args.pre_normalization = []
    args.dropout = []


