# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

from .seqlike_ew_predictor import SeqLike_EleWise_Predictor
from ..downstream import EnsembleDownstreamStreamModule

def choose_elewise_predictor(elewise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    if "#ensemble-" in elewise_predictor_name:
        elewise_predictor_name, num_folds = elewise_predictor_name.split("#ensemble-")
        num_folds = int(num_folds)
    else:
        num_folds = 1

    if num_folds > 1:
        fold_predictors = {}

    for fold_i in range(num_folds):
        if 'seq-like' in elewise_predictor_name:
            elewise_predictor = SeqLike_EleWise_Predictor.create_module_with_name(
                elewise_predictor_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
            )
        elif elewise_predictor_name == "none":
            elewise_predictor = None
            print("Without Independent Elewise Predictor!")
        else:
            raise Exception("Wrong Backbone Type!")

        if num_folds > 1:
            fold_predictors["{}".format(fold_i)] = elewise_predictor
            if fold_i == num_folds - 1:
                elewise_predictor = EnsembleDownstreamStreamModule(
                    fold_predictors, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
                )

    return elewise_predictor