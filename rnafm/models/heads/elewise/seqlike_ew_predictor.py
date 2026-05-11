# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""


from torch import nn
import torch
from ..downstream import DownStreamModule


class SeqLike_EleWise_Predictor(DownStreamModule):
    """
    SeqLike_EleWise_Predictor refers to the model whose input is sequence-like. It involves one key:
    1.How to process seq-like embedding
    In this module, we don't need to do any pre-processing regarding the embeddings, because they are naturally seq-like
    therefore, we only need specify 'processing' options in the calling name.
    """

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                 pre_proj_type="none", proj_type="linear", post_proj_type="none", num_classes=2):
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        self.pre_proj_type = pre_proj_type
        self.proj_type = proj_type
        self.post_proj_type = post_proj_type
        self.num_classes = num_classes

        # 0.hyper parameters
        self.pre_input_dim = self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["elewise"]
        self.pre_input_dim = self.pre_input_dim * (1 + self.fuse_dim["ds_extra"]["pairwise"])
        if self.fuse_dim["ds_extra"]["seqwise"] != 0 and self.proj_type == "none" and "ctl" not in self.pre_proj_type:
            raise Exception("We can not use 'none' as proj because we have extra seqwise features ")
        elif self.fuse_dim["ds_extra"]["seqwise"] != 0 or self.proj_type != "none":
            if "cnn" in self.pre_proj_type:
                self.pre_output_dim = 64
            else:
                self.pre_output_dim = self.pre_input_dim
        else:
            self.pre_output_dim = self.num_classes

        # self.input_dim = self.pre_output_dim * (1 + self.fuse_dim["ds_extra"]["pairwise"]) + self.fuse_dim["ds_extra"]["seqwise"]
        self.input_dim = self.pre_output_dim + self.fuse_dim["ds_extra"]["seqwise"]

        # phase 1: cross elements
        pre_dropout = 0 if "pre" not in downstream_args["dropout"] else downstream_args["dropout"]["pre"]
        if self.pre_proj_type == "cnn":
            self.pre_proj = self.create_cnn("1d", self.pre_input_dim, self.pre_output_dim, hidden_dim=64, kernal_size=3,
                                            num_hidden_blocks=12, pooling="none")
        elif self.pre_proj_type == "cnn-in":
            self.pre_proj = self.create_cnn("1d", self.pre_input_dim, self.pre_output_dim, hidden_dim=64, kernal_size=9,
                                            num_hidden_blocks=4, pooling="none", norm=nn.InstanceNorm1d)  # 16
        elif "ctl" in self.pre_proj_type:  # multihead attention classifier
            num_heads = 1
            skip_connect = True if self.pre_proj_type.startswith("rctl") else False
            ffn_type = "single"
            if self.proj_type == "none":
                head_dim = self.pre_input_dim  # self.pre_input_dim
                ctl_out_dim = self.num_classes
            else:
                head_dim = self.pre_output_dim  # self.pre_input_dim
                ctl_out_dim = 0

            if "-" in self.pre_proj_type:
                sub_infos = self.pre_proj_type.split("-")
                for sub_info in sub_infos[1:]:
                    if sub_info.startswith("d"):
                        head_dim = int(sub_info.replace("d", ""))
                    elif sub_info.startswith("h"):
                        num_heads = int(sub_info.replace("h", ""))
                        self.input_dim *= num_heads
                    elif sub_info.startswith("c"):
                        ctl_out_dim = int(sub_info.replace("c", ""))
                        self.input_dim = num_classes + self.fuse_dim["ds_extra"]["seqwise"]
                    elif sub_info == "s":
                        ffn_type = "single"
                    elif sub_info == "m":
                        ffn_type = "multiple"

            self.pre_proj = self.create_compact_transformer_layer(
                self.pre_input_dim,
                head_dim=head_dim,
                num_heads=num_heads,
                out_dim=ctl_out_dim,
                drop_rate=pre_dropout,
                skip_connect=skip_connect,
                ffn_type=ffn_type,
                out_type="elewise",
            )
        elif "mer-" in self.pre_proj_type:   # concat or mean embeddings of k successive position
            # 3mer-cat, 3mer-avg
            self.kmer_fuse_k, self.kmer_fuse_type = self.pre_proj_type.split("mer-")
            if self.kmer_fuse_type == "cat":
                self.input_dim = self.input_dim * self.kmer_fuse_k
            elif self.kmer_fuse_type == "avg":
                self.input_dim = self.input_dim
            else:
                raise Exception("Unknown Kmer fusion type: {}".format(self.kmer_fuse_type))
        elif self.pre_proj_type == "covid-hybrid":
            from ..modules import COVID_Hybrid_Model
            self.pre_proj = COVID_Hybrid_Model(
                self.pre_input_dim,
                num_classes=num_classes,
                num_pw_dim=self.fuse_dim["ds_extra"]["pairwise"]
            )
        elif self.pre_proj_type == "none":
            self.pre_proj = None

        # phase 2: along element
        main_dropout = 0 if "main" not in downstream_args["dropout"] else downstream_args["dropout"]["main"]
        if "#ba" in self.proj_type:  # binary availability
            self.num_classes *= 2

        if self.proj_type.startswith("linear"):
            self.proj = self.create_linear(self.input_dim, self.num_classes, drop=main_dropout)
        elif self.proj_type.startswith("mlp-ln"):
            self.proj = self.create_mlp(self.input_dim, self.num_classes, hidden_dim=self.input_dim, drop=main_dropout, head_type="mlp-ln")  # self.input_dim
        elif self.proj_type.startswith("mlp"):
            self.proj = self.create_mlp(self.input_dim, self.num_classes, self.input_dim, drop=main_dropout, head_type="mlp")
        elif self.proj_type == "covid1":
            from ..modules import COVID_Model1
            self.proj = COVID_Model1(self.input_dim, self.num_classes)
        elif self.proj_type == "none":
            self.proj = None

        # phase 3: post process
        self.post_amp = 1
        if self.post_proj_type == "sigmoid":
            self.post_proj = nn.Sigmoid()
        elif self.post_proj_type == "tanh":
            self.post_proj = nn.Tanh()
        elif self.post_proj_type == "relu":
            self.post_proj = nn.ReLU()
        elif self.post_proj_type == "elu":
            self.post_proj = nn.ELU()
        elif self.post_proj_type == "elu-half":
            # self.post_amp = 0.5
            self.post_proj = nn.ELU(alpha=0.5)
        elif self.post_proj_type == "clip-covid":
            self.clip_min = -0.5
            self.post_proj = None
        elif self.post_proj_type == "none":
            self.post_proj = None

    def forward(self, inputs):
        tokens = inputs["token"]
        embed_preprocess = "strip" if "ctl" not in self.pre_proj_type else "none"  # for elewise task, we exclude cls

        fused_input = self.fuse_input(inputs, embed_preprocess=embed_preprocess, combine="concat")

        fused_ew_input = fused_input["elewise"]

        # integrate pairwise (matmul)
        fused_pw_input = fused_input["pairwise"]
        if fused_pw_input is not None:
            fused_pw_input = fused_pw_input * (fused_pw_input != -1)
            paired_ew_output = torch.einsum("bdi,bkij->bkdj", fused_ew_input, fused_pw_input)
            paired_ew_output = paired_ew_output.reshape(paired_ew_output.shape[0], -1, paired_ew_output.shape[-1])
            fused_ew_input = torch.cat([fused_ew_input, paired_ew_output], dim=1)

        # 1.pre proj
        if "ctl" in self.pre_proj_type:
            select_token_key = self.backbone_args["combination"].name if "combination" in self.backbone_args else list(self.backbone_args.keys())[0]
            for forward_key in inputs["token"].keys():
                model_key, input_name = forward_key.split(":")
                if model_key != select_token_key:
                    continue
                tokens = inputs["token"][forward_key]
                alphabet = self.backbone_alphabet[model_key]
                atten_mask = tokens != alphabet.padding_idx
                break
            results = self.pre_proj(fused_ew_input.permute((0, 2, 1)), atten_mask)   # [0].squeeze(dim=-1)
            cross_ew_output = results["output"]
            atten_weight = results["atten_weight"]
            cross_ew_output, _ = self.remove_pend_tokens_1d(tokens, cross_ew_output, alphabet)
            cross_ew_output = cross_ew_output.squeeze(dim=-1)
        elif "mer-" in self.pre_proj_type:
            fused_ew_input = fused_ew_input.view(fused_ew_input.shape[0], fused_ew_input.shape[1], self.kmer_fuse_k, -1)
            if self.kmer_fuse_type == "cat":
                cross_ew_output = fused_ew_input.view(fused_ew_input.shape[0], -1, fused_ew_input.shape[-1])
            elif self.kmer_fuse_type == "avg":
                cross_ew_output = fused_ew_input.mean(dim=-2)
            else:
                raise Exception
        elif self.pre_proj_type == "covid-hybrid":
            cross_ew_output = self.pre_proj(fused_ew_input, fused_input["pairwise"])
            return cross_ew_output
        elif self.pre_proj_type == "none":
            cross_ew_output = fused_ew_input
        else:
            cross_ew_output = self.pre_proj(fused_ew_input).squeeze(dim=-1)
        fused_ew_input = cross_ew_output

        # integrate seqwise
        fused_sw_input = fused_input["seqwise"]
        if fused_sw_input is not None:
            length = fused_ew_input.shape[-1]
            fused_ew_input = torch.cat([
                fused_sw_input.unsqueeze(dim=-1).expand(
                    (fused_sw_input.shape[0], fused_sw_input.shape[1], length)
                ),
                fused_ew_input
            ], dim=1)

        # if "flatten_depth" in tokens:  # actually we need to do this in advance, only to the model's embeddings
        #     src_length = max(inputs["length"])
        #     recover_depth = tokens["flatten_depth"]
        #     pseudo_bs, emb_dim, pseudo_length = fused_ew_input.shape
        #     flatten_bs = pseudo_bs // recover_depth
        #     fused_ew_input = fused_ew_input.view(flatten_bs, recover_depth, emb_dim, pseudo_length)
        #     fused_ew_input = fused_ew_input.permute(0, 3, 1, 2)
        #     fused_ew_input = fused_ew_input.reshape(flatten_bs, -1, emb_dim)
        #     fused_ew_input = fused_ew_input.permute(0, 2, 1)[:, :, :src_length]

        # B, D, L -> B, L, D
        fused_ew_input = fused_ew_input.permute(0, 2, 1)

        # 2. main proj
        if self.proj_type.startswith("linear") or self.proj_type.startswith("mlp"):
            output = self.proj(fused_ew_input)
        elif self.proj_type == "none":
            output = fused_ew_input
        else:
            output = self.proj(fused_ew_input)

        # 3.post proj
        if "clip" in self.post_proj_type:
            output = output.clip(min=self.clip_min)
        elif self.post_proj_type != "none":
            output = self.post_proj(output) * self.post_amp

        # B, L, C -> B, C, L
        output = output.permute(0, 2, 1)
        output = torch.squeeze(output, dim=1)

        return output   # B, (C), L

    @classmethod
    def create_module_with_name(cls, module_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        try:
            _, pre_proj_type, proj_type, post_proj_type, num_class = module_name.split("_")
        except:
            _, pre_proj_type, proj_type, num_class = module_name.split("_")
            post_proj_type = "none"
        num_class = int(num_class)
        module = cls(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                     pre_proj_type=pre_proj_type, proj_type=proj_type, post_proj_type=post_proj_type,
                     num_classes=num_class)
        return module


