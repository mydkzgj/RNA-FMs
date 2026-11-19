# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""


from torch import nn
import torch
from ..base import BaseHead
from rnafm.models.heads import (
    acquire_default_args,
    register_head,
    register_head_architecture,
    normalize_head_config,
)


@register_head("ImageLike-Pairwise", "ImageLike-PairWise", "Img-PW")
class ImageLike_PairWise_Predictor(BaseHead):
    """
    ImageLikePredictor refers to the model whose input is image-like. It involves two keys:
    1.How to initialize the image-like input: pairwise concat embedding or concat with extra feature maps
    2.How to process image, actually with CNN.
    therefore, we should specify 'initialization' and 'processing' options in the calling name.
    """

    @staticmethod
    def add_args(parser):
        BaseHead.add_common_args(parser, default_type="pairwise")
        # img-like architecture-specific fields
        parser.add_argument("--pre-embed-proj-type", dest="pre_embed_proj_type", default="pwc")
        parser.add_argument("--pre-atten-proj-type", dest="pre_atten_proj_type", default="none")
        parser.add_argument("--proj-type", dest="proj_type", default="linear")
        parser.add_argument("--post-proj-type", dest="post_proj_type", default="none")
        parser.add_argument("--num-classes", dest="num_classes", type=int, default=2)
        parser.add_argument("--legacy-upper-symmetric", action="store_true", default=False)

    @classmethod
    def acquire_default_args(cls, parser=None, arch_config=None, overrides=None):
        return acquire_default_args(
            cls,
            parser=parser,
            arch_config=arch_config,
            overrides=overrides,
        )

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                 pre_embed_proj_type="pwc", pre_atten_proj_type="apc",
                 proj_type="linear", post_proj_type="none", num_classes=2):
        """
        :param downstream_args:
        :param backbone_args:
        :param backbone_alphabet:
        :param pre_embed_proj_type: "none", "pwc" (pairwise concat), "mdp"
        :param pre_atten_proj_type: "none", "pwc" (pairwise concat), "pwa" (add), "apc"
        :param proj_type:
        :param num_classes:
        """
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        self.pre_embed_proj_type = pre_embed_proj_type   # "none", "pwc", "mdp"
        self.pre_atten_proj_type = pre_atten_proj_type   # "none", "pwc", "pwa", "apc"
        self.proj_type = proj_type
        self.post_proj_type = post_proj_type
        self.num_classes = num_classes
        self.symmetric = True

        # phase 1:
        pre_dropout = 0 if "pre" not in downstream_args["dropout"] else downstream_args["dropout"]["pre"]
        # (1). embedding-based: elewise to pairwise
        # elewise (Not limited to embedding from language model, but all elewise features. Therefore, it is not incoporated into the fuse_input function)
        if self.pre_embed_proj_type != "none":
            if self.fuse_dim["ds_embed"] == 0 and self.fuse_dim["ds_extra"]["elewise"] == 0:
                raise Exception("You can not choose {} mode for pre_embed_proj with elewise input of dim 0".format(self.pre_embed_proj_type))

            if self.pre_embed_proj_type == "pwc":
                self.pre_embed_proj = None
                self.pre_elewise_output_dim = (self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["elewise"]) * 2
            elif self.pre_embed_proj_type == "sdp" or self.pre_embed_proj_type == "mdp":
                input_dim = self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["elewise"]
                head_dim = 64
                num_head = 20 if self.pre_embed_proj_type == "mdp" else 1
                compute_mean = "product"
                output_dim = self.num_classes if self.proj_type == "none" and self.pre_atten_proj_type == "none" and num_head != self.num_classes else 0
                self.pre_embed_proj = self.create_mdp(input_dim, head_dim, num_head, output_dim, compute_mean)
                self.pre_elewise_output_dim = num_head
            elif self.pre_embed_proj_type == "mac":  # multihead attention classifier
                head_dim = self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["elewise"]  # self.pre_input_dim
                num_heads = 1
                num_classes = 0
                skip_connect = False

                if "-" in self.pre_embed_proj_type:
                    sub_infos = self.pre_embed_proj_type.split("-")
                    for sub_info in sub_infos:
                        if sub_info.startswith("d"):
                            head_dim = int(sub_info.replace("d", ""))
                        elif sub_info.startswith("h"):
                            num_heads = int(sub_info.replace("h", ""))
                            self.input_dim *= num_heads
                        elif sub_info.startswith("c"):
                            num_classes = int(sub_info.replace("c", ""))
                            self.input_dim = num_classes + self.fuse_dim["ds_extra"]["seqwise"]
                        elif sub_info.startswith("sc"):
                            skip_connect = True

                self.pre_embed_proj = self.create_compact_transformer_layer(
                    head_dim,
                    head_dim=head_dim,
                    num_heads=num_heads,
                    num_classes=num_classes,  # self.num_classes,
                    drop_rate=pre_dropout,
                    skip_connect=skip_connect,
                    out_type="pairwise",
                )
                self.pre_elewise_output_dim = head_dim
            else:
                raise Exception("Unsupported pre_embed_proj: {}".format(self.pre_embed_proj_type))
        else:
            self.pre_embed_proj = None
            self.pre_elewise_output_dim = 0

        # (2). attention-based
        if self.pre_atten_proj_type != "none":
            if self.fuse_dim["ds_atten"] == 0:
                raise Exception("You can not choose {} mode for pre_atten_proj with attention map input of dim 0".format(self.pre_atten_proj_type))

            if self.pre_atten_proj_type == "pwc":
                self.pre_pairwise_output_dim = self.fuse_dim["ds_atten"] * 2 # + self.fuse_dim["ds_extra"]["pairwise"]
            elif self.pre_atten_proj_type == "apc":
                self.pre_pairwise_output_dim = self.fuse_dim["ds_atten"] # + self.fuse_dim["ds_extra"]["pairwise"]
            else:
                raise Exception("Unsupported pre_atten_proj: {}".format(self.pre_atten_proj_type))
        else:
            self.pre_pairwise_output_dim = 0
        self.pre_pairwise_output_dim += self.fuse_dim["ds_extra"]["pairwise"]

        # phase 2: process seq-wise
        self.input_dim = self.fuse_dim["ds_extra"]["seqwise"] + self.pre_elewise_output_dim + self.pre_pairwise_output_dim

        main_dropout = 0 if "main" not in downstream_args["dropout"] else downstream_args["dropout"]["main"]
        if self.proj_type == "max":
            self.proj = self.create_reduce_layer(reduction_type="max")
        elif self.proj_type == "mean":
            self.proj = self.create_reduce_layer(reduction_type="mean")
        elif self.proj_type == "linear":
            self.proj = self.create_linear(self.input_dim, self.num_classes)
        elif self.proj_type == "mlp":
            self.proj = self.create_mlp(self.input_dim, self.num_classes, hidden_dim=512, drop=0.3)
        elif self.proj_type == "cnn":
            # self.proj = self.create_cnn("2d", self.input_dim, self.num_classes, hidden_dim=64, kernal_size=3,
            #                             num_hidden_blocks=6, pooling="none")
            self.proj = self.create_cnn("2d", self.input_dim, 64, hidden_dim=64, kernal_size=3,
                                        num_hidden_blocks=6, pooling="none")
            self.final_linear = nn.Linear(64, self.num_classes)
        elif self.proj_type == "cnn-in":
            # self.proj = self.create_cnn("2d", self.input_dim, self.num_classes, hidden_dim=64, kernal_size=3,
            #                            num_hidden_blocks=32, pooling="none", norm=nn.InstanceNorm2d)
            self.proj = self.create_cnn("2d", self.input_dim, 64, hidden_dim=64, kernal_size=3,
                                        num_hidden_blocks=8, pooling="none", norm=nn.InstanceNorm2d) # 16 8 for distill
            self.final_linear = nn.Linear(64, self.num_classes)
        elif self.proj_type == "resnet":
            self.proj = self.create_resnet2d(self.input_dim, self.num_classes, hidden_dim=64, num_hidden_blocks=32)
        elif self.proj_type == "adapt-linear":
            self.proj = self.create_adaptive_linear()
        elif self.proj_type == "rec-linear":
            self.proj = self.create_atten_rec_linear()
        elif self.proj_type == "none":
            self.proj = None

        # phase 3: post process
        if self.post_proj_type == "sigmoid":
            self.post_proj = nn.Sigmoid()
        elif self.post_proj_type == "tanh":
            self.post_proj = nn.Tanh()
        elif self.post_proj_type == "none":
            self.post_proj = None


    def forward(self, inputs):
        #tokens = inputs["token"]
        embed_preprocess = "strip" if "mac" not in self.pre_embed_proj_type else "none"

        fused_input = self.fuse_input(
            inputs, combine="concat", embed_preprocess=embed_preprocess, atten_preprocess=self.pre_atten_proj_type
        )
        fused_sw_input = fused_input["seqwise"]
        fused_ew_input = fused_input["elewise"]     # B, D, L
        fused_pw_input = fused_input["pairwise"]    # B, D, L, L

        all_input = []

        # 1.pre proj
        # (1).seqwise to pairwise
        if fused_sw_input is not None:
            length = fused_pw_input.shape[-1] if fused_pw_input is not None else fused_ew_input.shape[-1]
            all_input.append(
                fused_sw_input.unsqueeze(dim=-1).unsqueeze(dim=-1).expand(
                    (fused_sw_input.shape[0], fused_sw_input.shape[1], length, length)
                )
            )

        # (2).elewise to pairwise
        if fused_ew_input is not None and self.pre_embed_proj_type != "none":
            if self.pre_embed_proj_type == "pwc":
                batch_size, fuse_dim, seqlen = fused_ew_input.size()
                embeddings = fused_ew_input.unsqueeze(-1).expand(batch_size, fuse_dim, seqlen, seqlen)
                embeddings_T = embeddings.permute(0, 1, 3, 2)
                pairwise_embeddings = torch.cat([embeddings, embeddings_T], dim=1)
            elif self.pre_embed_proj_type == "sdp" or self.pre_embed_proj_type == "mdp":
                pairwise_embeddings = self.pre_embed_proj(fused_ew_input.permute((0, 2, 1)))
            elif self.pre_embed_proj_type == "mac":
                select_token_key = self.backbone_args["combination"].name if "combination" in self.backbone_args else list(self.backbone_args.keys())[0]
                for forward_key in inputs["token"].keys():
                    model_key, input_name = forward_key.split(":")
                    if model_key != select_token_key:
                        continue
                    tokens = inputs["token"][forward_key]
                    alphabet = self.backbone_alphabet[model_key]
                    atten_mask = tokens != alphabet.padding_idx
                    break
                pairwise_embeddings, atten_weight, _, _ = self.pre_embed_proj(fused_ew_input.permute((0, 2, 1)), atten_mask)  # [0].squeeze(dim=-1)
                pairwise_embeddings, _ = self.remove_pend_tokens_2d(tokens, pairwise_embeddings, alphabet)
                pairwise_embeddings = pairwise_embeddings.squeeze(dim=-1)
            else:
                raise Exception
            all_input.append(pairwise_embeddings)

        # (3).pairwise to pairwise
        if fused_pw_input is not None:
            # if self.pre_atten_proj_type != "none":
            all_input.append(fused_pw_input)

        fused_pw_input = torch.cat(all_input, dim=1)

        # if self.symmetric == True:
        #     # half copy
        #     lower_triangular_input = torch.tril(fused_pw_input)
        #     upper_triangular_input = torch.tril(fused_pw_input, diagonal=-1).permute(0, 1, 3, 2)
        #     fused_pw_input = lower_triangular_input + upper_triangular_input
        #     # only half
        #     #fused_pw_input = torch.tril(fused_pw_input, diagonal=-1)

        # 2.main proj
        # features: B x C x T x T
        #fused_pw_input = fused_pw_input.to(next(self.parameters()))  # attentions always float32, may need to convert to float16
        #fused_pw_input = symmetrize(fused_pw_input)   #apc(symmetrize(attentions))
        if self.proj_type == "linear" or self.proj_type == "attenmap" or self.proj_type == "rec-linear":
            fused_pw_input = fused_pw_input.permute(0, 2, 3, 1)
            output = self.proj(fused_pw_input)
            output = output.permute(0, 3, 1, 2)
        elif self.proj_type == "cnn" or self.proj_type == "cnn-in" or self.proj_type == "resnet" or self.proj_type == "adapt-linear" or self.proj_type == "max" or self.proj_type == "mean":
            output = self.proj(fused_pw_input)
            if getattr(self, "final_linear", None) is not None:
                output = output.permute(0, 2, 3, 1)
                output = self.final_linear(output)
                output = output.permute(0, 3, 1, 2)

        elif self.proj_type == "none":
            output = fused_pw_input

        if self.symmetric == True:
            if getattr(self, "legacy_upper_symmetric", False):
                upper_triangular_output = torch.triu(output)
                lower_triangular_output = torch.triu(output, diagonal=1).permute(0, 1, 3, 2)
                output = upper_triangular_output + lower_triangular_output
                output = torch.squeeze(output, dim=1)
            else:
                # reverse and add
                output = (output + output.permute(0, 1, 3, 2)) / 2
                output = torch.squeeze(output, dim=1)

            # max
            # output = torch.max(output, output.permute(0, 1, 3, 2))
            # output = torch.squeeze(output, dim=1)

            # half copy
            # lower_triangular_output = torch.tril(output)
            # upper_triangular_output = torch.tril(output, diagonal=-1).permute(0, 1, 3, 2)
            # output = lower_triangular_output + upper_triangular_output

        # 3.post proj
        if self.post_proj_type != "none":
            output = self.post_proj(output)

        output = torch.squeeze(output, dim=1)

        return output   # B, (C), L, L

    _SPEC_FIELDS = ("pre_embed_proj_type", "pre_atten_proj_type", "proj_type", "post_proj_type", "num_classes")

    @staticmethod
    def _canonical_name(spec):
        """Pack the structured spec back into the legacy name string (used as the
        module alias / dict key; keeps model keys + legacy remap stable)."""
        return "img-like_{pre_embed_proj_type}_{pre_atten_proj_type}_{proj_type}_{post_proj_type}_{num_classes}".format(**spec)

    @classmethod
    def build_head(cls, head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        downstream_args = normalize_head_config(downstream_args, backbone_args)
        name = downstream_args.get("name")
        if name:
            # config-sugar form: architecture packed in the name string -> parse it
            spec_name = name.split(":", 1)[0]
            target = name.split(":", 1)[1] if ":" in name else (downstream_args.get("target") or "target")
            _, *vals = spec_name.split("_")
            spec = dict(zip(cls._SPEC_FIELDS, vals))
            spec["num_classes"] = int(spec["num_classes"])
        else:
            # preferred form: structured fields are the source of truth
            spec = {f: downstream_args.get(f) for f in cls._SPEC_FIELDS}
            spec["num_classes"] = int(spec["num_classes"])
            target = downstream_args.get("target") or "target"
        # derive the canonical alias <packed>:<target> (in-memory key; native head
        # files no longer embed it, but model keys + legacy remap rely on it)
        downstream_args["name"] = cls._canonical_name(spec) + ":" + target
        module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap, **spec)
        module.downstream_arch_args = downstream_args
        if downstream_args.get("legacy_upper_symmetric", False):
            module.legacy_upper_symmetric = True
        return module

    @classmethod
    def create_module_with_name(cls, module_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        # legacy name-string path (used by the old Baseline via choose_pairwise_predictor)
        _, pre_embed_proj_type, pre_atten_proj_type, proj_type, post_proj_type, num_class = module_name.split("_")
        num_class = int(num_class)
        module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                     pre_embed_proj_type=pre_embed_proj_type, pre_atten_proj_type=pre_atten_proj_type,
                     proj_type=proj_type, post_proj_type=post_proj_type, num_classes=num_class)
        return module


# arch name = the downstream field of the ckpt file name (backbone-agnostic):
# file <backbone>_<arch>_<data>.pt -> field 2 is the arch. One arch ("RNA-SS-Predictor")
# serves every backbone (input dims derived at build time) and every dataset
# (PDB-All / PDB-TR1 / RNAStralign / bpRNA -> weights only).
@register_head_architecture("Img-PW", "RNA-SS-Predictor")
def ss_predictor(args):
    # structured architecture spec (no packed name string; alias derived from these)
    args.target = "r-ss"
    args.pre_embed_proj_type = "pwc"
    args.pre_atten_proj_type = "none"
    args.proj_type = "resnet"
    args.post_proj_type = "none"
    args.num_classes = 1
    args.type = "pairwise"
    args.need_token = True
    args.need_logit = False
    args.need_embedding = [-1]
    args.need_attention = []
    args.need_extrafeat = []
    args.pre_reduction = ["embed:128"]
    args.pre_normalization = []
    args.dropout = []
    args.legacy_upper_symmetric = True
