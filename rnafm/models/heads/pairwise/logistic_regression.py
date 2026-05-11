# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com

reproduction of unsupervised model in esm1b.
just as a reference
"""
from torch import nn
from .image_like_predictor import ImageLikePredictor

def symmetrize(x):
    "Make layer symmetric in final two dimensions, used for contact prediction."
    return x + x.transpose(-1, -2)

def apc(x):
    "Perform average product correct, used for contact prediction."
    a1 = x.sum(-1, keepdims=True)
    a2 = x.sum(-2, keepdims=True)
    a12 = x.sum((-1, -2), keepdims=True)

    avg = a1 * a2
    avg.div_(a12)  # in-place to reduce memory
    normalized = x - avg

    return normalized

class LogisticRegression(ImageLikePredictor):
    """Performs symmetrization, apc, and computes a logistic regression on the output features"""
    """
    copy from build-in contact predictor
    """

    def __init__(self, backbone_args, backbone_alphabet, backbone_inputmap,
                 need_token=False, need_attention=[], need_embedding=[], need_extrafeat=[]):
        super().__init__(backbone_args, backbone_alphabet, backbone_inputmap)
        self.in_features = self.backbone_args.attention_heads * self.backbone_args.layers
        self.regression = nn.Linear(self.in_features, 1)
        self.activation = nn.Sigmoid()

    def forward(self, tokens, attentions):
        # remove auxiliary tokens
        attentions = self.remove_aux_tokens_in_attentions(tokens, attentions)

        batch_size, layers, heads, seqlen, _ = attentions.size()
        attentions = attentions.view(batch_size, layers * heads, seqlen, seqlen)

        # features: B x C x T x T
        attentions = attentions.to(next(self.parameters()))  # attentions always float32, may need to convert to float16
        #attentions = apc(symmetrize(attentions))
        attentions = attentions.permute(0, 2, 3, 1)
        return self.activation(self.regression(attentions).squeeze(3))