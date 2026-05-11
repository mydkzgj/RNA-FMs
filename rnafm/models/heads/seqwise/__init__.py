# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""
# from redevelop.model.seqwise_predictor.back.toehold_switch_predictor_separate import *
# from redevelop.model.seqwise_predictor.back.human_5_utr_predictor import *
# from redevelop.model.seqwise_predictor.back.ribozyme_predictor import *
from .veclike_sw_predictor import *
from .seqlike_sw_predictor import *
from ..downstream import EnsembleDownstreamStreamModule

def choose_seqwise_predictor(seqwise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    if "#ensemble-" in seqwise_predictor_name:
        seqwise_predictor_name, num_folds = seqwise_predictor_name.split("#ensemble-")
        num_folds = int(num_folds)
    else:
        num_folds = 1

    if num_folds > 1:
        fold_predictors = {}

    for fold_i in range(num_folds):
        if "vec-like" in seqwise_predictor_name:
            seqwise_predictor = VectorLike_SeqWise_Predictor.create_module_with_name(
                seqwise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
            )
        elif "seq-like" in seqwise_predictor_name:
            seqwise_predictor = SeqLike_SeqWise_Predictor.create_module_with_name(
                seqwise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
            )
        elif seqwise_predictor_name == "none":
            seqwise_predictor = None
            print("Without Independent Classifier! (Backbone with seqwise_predictor itself)")
        else:
            raise Exception("Wrong Classifier Type!")

        if num_folds > 1:
            fold_predictors["{}".format(fold_i)] = seqwise_predictor
            if fold_i == num_folds - 1:
                seqwise_predictor = EnsembleDownstreamStreamModule(
                    fold_predictors, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
                )

    return seqwise_predictor