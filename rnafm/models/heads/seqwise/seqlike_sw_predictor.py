# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""


from torch import nn
import torch
from ..downstream import DownStreamModule
from ..modules import CompactLayerNorm, SeqwiseEmbedding

class SeqLike_SeqWise_Predictor(DownStreamModule):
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
                        # 3.2
                        atten_mask = torch.stack([
                            tokens != alphabet.padding_idx,
                            # (tokens == 5) | (tokens == 6) | (tokens == alphabet.cls_idx),
                            # (tokens == 5) | (tokens == 7) | (tokens == alphabet.cls_idx),
                            # (tokens == 6) | (tokens == 7) | (tokens == alphabet.cls_idx),
                            (tokens == 5) | (tokens == alphabet.cls_idx),
                            (tokens == 6) | (tokens == alphabet.cls_idx),
                            (tokens == 7) | (tokens == alphabet.cls_idx),
                        ], dim=1)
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


