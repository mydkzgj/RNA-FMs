# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

from .imglike_pw_predictor import ImageLike_PairWise_Predictor

def choose_pairwise_predictor(pairwise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    """
    :param pairwise_predictor_name:
    :param backbone_args:
    :param backbone_alphabet:
    :return:
    Methods Notes:
    1.Tied Row Attention - Based
    "build-in": the logistic regression based on multi-layer tied row attention (build-in)
    "LR": the logistic regression based on multi-layer tied row attention (external)
    "MultiLayerTiedRowAttention-$lr1,$lr2,...": could select layers and set num_classes additionally
                                                $lr in [1,12]
    2.Embedding - Based
    $reduction in {"first", "mean", "attention"}
    'InnerProduct-$reduction': PairwiseInnerProduct
    'PairwiseConcat-$reduction': PairwiseConcat + Linear
    'SelfAttention-$reduction': SelfAttention
    """
    if pairwise_predictor_name == 'build-in':
        pairwise_predictor = None
    elif "img-like" in pairwise_predictor_name:
        pairwise_predictor = ImageLike_PairWise_Predictor.create_module_with_name(
            pairwise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
        )
    elif 'dot-product' in pairwise_predictor_name:
        pairwise_predictor = ImageLike_PairWise_Predictor.create_module_with_name(
            "img-like_sdp_none_none_1_sym", downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
        )
    elif pairwise_predictor_name == "none":
        pairwise_predictor = None
        print("Without Independent Contact Predictor!")
    else:
        raise Exception("Wrong Backbone Type!")

    return pairwise_predictor