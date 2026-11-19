# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

from argparse import Namespace
import torch
from torch import nn
from .base import BaseBackbone

# ---------------------------------------------------------------------------
# Combined_Backbone
# ---------------------------------------------------------------------------

class CombinedBackbone(BaseBackbone):
    @staticmethod
    def parse_backbone_name(backbone_name):
        """Split 'Backbone:input_a,input_b' into name and inputmap entries."""
        if ":" not in backbone_name:
            return backbone_name, None
        backbone_base_name, backbone_inputs_str = backbone_name.split(":", 1)
        return backbone_base_name, backbone_inputs_str.split(",")

    @classmethod
    def build_combined_backbone(cls, backbone_names, backbone_combination):
        """Build a CombinedBackbone plus alphabet and input routing maps."""

        from rnafm.models.backbones import build_backbone

        combined_backbone_model = {}
        combined_backbone_alphabet = {}
        combined_backbone_inputmap = {}

        for backbone_name in backbone_names:
            backbone_base_name, backbone_inputs = cls.parse_backbone_name(backbone_name)
            backbone = build_backbone(backbone_base_name, backbone_inputs)
            combined_backbone_model[backbone_base_name] = backbone
            combined_backbone_alphabet[backbone_base_name] = backbone.alphabet
            combined_backbone_inputmap[backbone_base_name] = backbone.inputs

        if backbone_combination in ("concat", "sum"):
            import copy
            k_mer_list = []
            for key in combined_backbone_alphabet:
                theme = combined_backbone_alphabet[key].theme
                if theme == "r-seq":
                    k_mer_list.append(combined_backbone_alphabet[key].k_mer)
                elif theme == "p-seq":
                    k_mer_list.append(combined_backbone_alphabet[key].k_mer * 3)
                else:
                    raise NotImplementedError
            min_k_mer = min(k_mer_list)
            for key in combined_backbone_alphabet:
                if combined_backbone_alphabet[key].k_mer != min_k_mer:
                    continue
                backbone_alphabet = copy.copy(combined_backbone_alphabet[key])
                backbone_alphabet.prepend_cls = True
                backbone_alphabet.prepend_bos = False
                backbone_alphabet.append_eos = False
                backbone_inputs = combined_backbone_inputmap[key]
                break
            combined_backbone_alphabet[backbone_combination] = backbone_alphabet
            combined_backbone_inputmap[backbone_combination] = backbone_inputs

        combined_backbone = cls(
            backbone_names, backbone_combination,
            combined_backbone_model, combined_backbone_alphabet,
        )
        return combined_backbone, combined_backbone_alphabet, combined_backbone_inputmap

    def __init__(self, name_list, combination, module_dict, alphabet_dict):
        super().__init__()
        self.name_list = name_list
        self.combination = combination
        self.module_dict = nn.ModuleDict()
        self.alphabet_dict = alphabet_dict
        self.args = {}

        self.embedding_dims = []
        self.attention_heads = []
        for key in module_dict:
            self.module_dict[key] = module_dict[key]
            self.args[key] = module_dict[key].args
            self.embedding_dims.append(self.args[key].embed_dim)
            self.attention_heads.append(self.args[key].attention_heads)

        if combination != "none":
            self.args["combination"] = Namespace()
            self.args["combination"].embedding_dim_scale = 1
            self.args["combination"].attention_dim_scale = 1
            self.args["combination"].layers = 1
            self.args["combination"].embed_dim = 0
            self.args["combination"].attention_heads = 0

            if combination == "concat":
                for name in self.name_list:
                    model_key = name.split(":")[0]
                    num_input = len(name.split(":")[1].split(",")) if ":" in name else 1
                    self.args["combination"].embed_dim += num_input * self.args[model_key].embed_dim
                    self.args["combination"].attention_heads += num_input * self.args[model_key].attention_heads
                self.args["combination"].name = combination

            elif combination == "sum":
                for name in self.name_list:
                    model_key = name.split(":")[0]
                    if self.args["combination"].embed_dim == 0:
                        self.args["combination"].embed_dim = self.args[model_key].embed_dim
                    else:
                        assert self.args["combination"].embed_dim == self.args[model_key].embed_dim
                    if self.args["combination"].attention_heads == 0:
                        self.args["combination"].attention_heads = self.args[model_key].attention_heads
                    else:
                        assert self.args["combination"].attention_heads == self.args[model_key].attention_heads
                self.args["combination"].name = combination

    def core_forward(self, backbone_alias, backbone, input_token, *args, **kwargs):
        return backbone(input_token, **kwargs)

    def forward(self, x, inputmap, *args, **kwargs):
        results = {}
        for model_key in inputmap.keys():
            if model_key not in self.module_dict:
                continue
            backbone = self.module_dict[model_key]
            for input_name in inputmap[model_key]:
                forward_key = model_key + ":" + input_name
                if forward_key not in x:
                    continue
                results[forward_key] = self.core_forward(
                    model_key, backbone, x[forward_key], *args,
                    backbone_control_args=kwargs["backbone_control_args"][model_key],
                    return_cls_names=-1,
                    cls_input_types=backbone.cls_head_inputs if hasattr(backbone, "cls_head_inputs") else {},
                )

        if self.combination == "concat":
            results = self._combine_concat(x, results, inputmap)
        elif self.combination == "sum":
            results = self._combine_sum(x, results, inputmap)
        return results

    # ------------------------------------------------------------------
    # Combination helpers
    # ------------------------------------------------------------------

    def _get_kmer_theme_lists(self, results):
        k_mer_list, theme_list = [], []
        for forward_key in results:
            model_key = forward_key.split(":")[0]
            theme = self.alphabet_dict[model_key].theme
            if theme == "r-seq":
                k_mer_list.append(self.alphabet_dict[model_key].k_mer)
            elif theme == "p-seq":
                k_mer_list.append(self.alphabet_dict[model_key].k_mer * 3)
            else:
                raise NotImplementedError
            theme_list.append(theme)
        return k_mer_list, theme_list

    def _align_emb(self, emb, alphabet, k_mer, min_k_mer, min_theme):
        """Strip EOS and optionally repeat tokens to align k-mer granularity."""
        emb_new = emb[:, :-1, :] if alphabet.append_eos else emb
        if (alphabet.theme == min_theme and k_mer > min_k_mer) or \
                (alphabet.theme == "p-seq" and min_theme == "r-seq" and min_k_mer == 1):
            assert k_mer % min_k_mer == 0
            repeat_times = k_mer // min_k_mer
            bs, length, emb_dim = emb_new.shape
            emb_new = torch.cat([
                emb_new[:, 0:1, :],
                emb_new[:, 1:, :].repeat((1, 1, repeat_times)).view(bs, -1, emb_dim),
            ], dim=1)
        return emb_new

    def _combine_concat(self, x, results, inputmap):
        k_mer_list, theme_list = self._get_kmer_theme_lists(results)
        min_k_mer = min(k_mer_list)
        min_theme = "r-seq" if "r-seq" in theme_list else "p-seq"
        emb_concat = []
        for index, forward_key in enumerate(results):
            model_key = forward_key.split(":")[0]
            last_layer = self.args[model_key].layers
            alphabet = self.alphabet_dict[model_key]
            emb = results[forward_key]["representations"][last_layer]
            emb_concat.append(self._align_emb(emb, alphabet, k_mer_list[index], min_k_mer, min_theme))
        save_key = self.combination + ":" + inputmap[self.combination][0]
        return {save_key: {"representations": {0: torch.cat(emb_concat, dim=-1)}}}

    def _combine_sum(self, x, results, inputmap):
        k_mer_list, theme_list = self._get_kmer_theme_lists(results)
        min_k_mer = min(k_mer_list)
        min_theme = "r-seq" if "r-seq" in theme_list else "p-seq"
        emb_sum = 0
        for index, forward_key in enumerate(results):
            model_key = forward_key.split(":")[0]
            last_layer = self.args[model_key].layers
            alphabet = self.alphabet_dict[model_key]
            emb = results[forward_key]["representations"][last_layer]
            emb_sum = emb_sum + self._align_emb(emb, alphabet, k_mer_list[index], min_k_mer, min_theme)
        save_key = self.combination + ":" + inputmap[self.combination][0]
        return {save_key: {"representations": {0: emb_sum}}}
