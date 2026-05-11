# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""


from torch import nn
import torch
from ..downstream import DownStreamModule

class VectorLike_SeqWise_Predictor(DownStreamModule):
    """
    VectorLike_Predictor refers to the model whose input is vector-like. It involves two keys:
    1.How to initialize the vector-like input (how to pick or fuse specific embedding): bos, eos, mean1, mean2
    2.How to process vector, actually with Linear or MLP.
    therefore, we should specify 'initialization' (init) and 'processing' (proj) options in the calling name.
    """

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap,
                 pre_proj_type="bos", proj_type="linear", post_proj_type="none", num_classes=2, ):
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        self.pre_proj_type = pre_proj_type
        self.proj_type = proj_type
        self.post_proj_type = post_proj_type
        self.num_classes = num_classes

        self.input_dim = self.fuse_dim["ds_embed"] + self.fuse_dim["ds_extra"]["seqwise"]

        # phase 2: process
        main_dropout = 0 if "main" not in downstream_args["dropout"] else downstream_args["dropout"]["pre"]
        if self.proj_type == "linear":
            self.proj = self.create_linear(self.input_dim, self.num_classes, drop=main_dropout)
        elif self.proj_type == "mlp":
            self.proj = self.create_mlp(self.input_dim, self.num_classes, hidden_dim=self.input_dim, drop=0.0, head_type="mlp")
        elif self.proj_type == "mlp-ln":
            self.proj = self.create_mlp(self.input_dim, self.num_classes, hidden_dim=self.input_dim, drop=0.0, head_type="mlp-ln")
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
        # 1.pre proj
        #tokens = inputs["token"]
        fused_input = self.fuse_input(inputs, combine="concat", embed_preprocess=self.pre_proj_type)
        fused_sw_input = fused_input["seqwise"]

        # 2. main proj
        # features: B x C
        if self.proj_type == "linear" or self.proj_type == "mlp" or self.proj_type == "mlp-ln":
            output = self.proj(fused_sw_input)
        elif self.proj_type == "none":
            output = fused_sw_input

        # 3.post proj
        if self.post_proj_type != "none":
            output = self.post_proj(output)

        output = torch.squeeze(output, dim=1)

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


