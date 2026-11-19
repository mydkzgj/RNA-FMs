# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com

This is the base module for downstream task of a language model.
"""
from torch import nn
import torch
from functools import wraps
from typing import Optional, Dict

from collections import OrderedDict
from ..layers.predictor_utils import APC_Norm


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


class BaseHead(nn.Module):
    """
    Base module for downstream tasks (heads); counterpart of BaseBackbone.
    The upstream is specified for language model.
    The output from language model mainly include "embedding" and "attention map"
    Some of them may also need "token" or "extra-feat".

    downstream_args includes:
    need_token=False, need_logit=False, need_attention=[], need_embedding=[], need_extrafeat=[]
    """

    @staticmethod
    def add_common_args(parser, default_type="pairwise"):
        """Config fields shared by every head (consumed by estimate_input_dimension /
        get_downstream_input / normalize_head_config). Each head's add_args calls this,
        then adds only its own architecture-specific fields."""
        parser.add_argument("--name", default=None)           # optional packed-name sugar
        parser.add_argument("--target", default="target")     # output key written into results
        parser.add_argument("--type", default=default_type)   # pairwise | seqwise | elewise
        parser.add_argument("--need-token", dest="need_token", action="store_true", default=True)
        parser.add_argument("--no-need-token", dest="need_token", action="store_false")
        parser.add_argument("--need-logit", dest="need_logit", action="store_true", default=False)
        parser.add_argument("--need-embedding", nargs="*", default=[])
        parser.add_argument("--need-attention", nargs="*", default=[])
        parser.add_argument("--need-extrafeat", nargs="*", default=[])
        parser.add_argument("--pre-reduction", nargs="*", default=[])
        parser.add_argument("--pre-normalization", nargs="*", default=[])
        parser.add_argument("--dropout", nargs="*", default=[])

    def __init__(self, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        super().__init__()
        self.downstream_args = downstream_args
        self.backbone_args = backbone_args
        self.backbone_alphabet = backbone_alphabet
        self.backbone_inputmap = backbone_inputmap

        self.pre_redu_and_norm = self.estimate_input_dimension()

    def estimate_input_dimension(self):
        """
        default concatenate all inputs of similar shape (only dim different in the target concatenation dim)
        :return:
        """
        pre_redu_and_norm_modules = nn.ModuleDict()

        selected_extrafeat_num = len(self.downstream_args["need_extrafeat"].keys())

        if "combination" not in self.backbone_args:
            embed_pre_dim, atten_pre_dim = 0, 0
            for key in self.backbone_args:
                selected_embedding_num = len(self.downstream_args["need_embedding"][key]) if key in self.downstream_args["need_embedding"] else 0
                selected_attention_num = len(self.downstream_args["need_attention"][key]) if key in self.downstream_args["need_attention"] else 0

                embedding_dim = self.backbone_args[key].embed_dim
                attention_dim = self.backbone_args[key].attention_heads

                embedding_dim_scale = self.backbone_args[key].embedding_dim_scale
                attention_dim_scale = self.backbone_args[key].attention_dim_scale

                num_inputs = len(self.backbone_inputmap[key])

                embed_pre_dim += selected_embedding_num * embedding_dim * embedding_dim_scale * num_inputs
                atten_pre_dim += selected_attention_num * attention_dim * attention_dim_scale * num_inputs
        else:
            embed_pre_dim = self.backbone_args["combination"].embed_dim if self.downstream_args["need_embedding"] != {} else 0
            atten_pre_dim = self.backbone_args["combination"].attention_heads if self.downstream_args["need_attention"] != {} else 0

        self.fuse_dim = {}

        # 1. embedding
        embed_redu_and_norm_orderdict = OrderedDict()
        if embed_pre_dim > 0:
            # (1) reduction
            if "embed" in self.downstream_args["pre_reduction"]:
                ds_embed_dim = self.downstream_args["pre_reduction"]["embed"]
                embed_redu_and_norm_orderdict["reduction"] = nn.Linear(embed_pre_dim, ds_embed_dim)
            else:
                ds_embed_dim = embed_pre_dim
            # (2) norm
            if "embed" in self.downstream_args["pre_normalization"]:
                norm_type = self.downstream_args["pre_normalization"]["embed"]
                if norm_type == "LN":
                    embed_redu_and_norm_orderdict["norm"] = nn.LayerNorm(ds_embed_dim)
                else:
                    raise Exception("Unknown Norm Type {} for embedding".format(norm_type))
            elif self.downstream_args["pre_normalization"] == "all":  # default is LayerNorm for embedding
                embed_redu_and_norm_orderdict["norm"] = nn.LayerNorm(ds_embed_dim)
        else:
            ds_embed_dim = embed_pre_dim
        # (3) create reduction and norm module
        if embed_redu_and_norm_orderdict:
            pre_redu_and_norm_modules["embedding"] = nn.Sequential(embed_redu_and_norm_orderdict)
        # (4) compute feature dim for ds
        self.fuse_dim["ds_embed"] = ds_embed_dim
        # if fuse_type == "seqwise":
        #     self.fuse_dim["seqwise"] += ds_embed_dim  # seqwise
        # else:  #elif fuse_type == "elewise":
        #     self.fuse_dim["elewise"] += ds_embed_dim  # elewise

        # elif fuse_type == "pairwise":
        #     self.fuse_dim["pairwise"] += ds_embed_dim * 2  # pairwise

        # 2. attention
        atten_redu_and_norm_orderdict = OrderedDict()
        if atten_pre_dim > 0:
            # (1) reduction
            if "atten" in self.downstream_args["pre_reduction"]:
                ds_atten_dim = self.downstream_args["pre_reduction"]["atten"]
                atten_redu_and_norm_orderdict["reduction"] = nn.Conv2d(atten_pre_dim, ds_atten_dim, kernel_size=1)
            else:
                ds_atten_dim = atten_pre_dim
            # (2) norm
            if "atten" in self.downstream_args["pre_normalization"]:
                norm_type = self.downstream_args["pre_normalization"]["atten"]
                if norm_type == "IN":
                    atten_redu_and_norm_orderdict["norm"] = nn.InstanceNorm2d(ds_atten_dim)
                elif norm_type == "BN":
                    atten_redu_and_norm_orderdict["norm"] = nn.BatchNorm2d(ds_atten_dim)
                elif norm_type == "APCN":
                    atten_redu_and_norm_orderdict["norm"] = APC_Norm()
                else:
                    raise Exception("Unknown Norm Type {} for attention".format(norm_type))
            elif self.downstream_args["pre_normalization"] == "all":
                atten_redu_and_norm_orderdict["norm"] = nn.InstanceNorm2d(ds_atten_dim)
        else:
            ds_atten_dim = atten_pre_dim
        # (3) create reduction and norm module
        if atten_redu_and_norm_orderdict:
            pre_redu_and_norm_modules["attention"] = nn.Sequential(atten_redu_and_norm_orderdict)
        # (4) compute feature dim for ds
        self.fuse_dim["ds_atten"] = ds_atten_dim
        #self.fuse_dim["pairwise"] += ds_atten_dim

        # 3. extra
        self.fuse_dim["ds_extra"] = {
            "seqwise": 0,
            "elewise": 0,
            "pairwise": 0
        }

        for extra_feat_name in self.downstream_args["need_extrafeat"].keys():
            # (1) reduction
            efeat_redu_and_norm_orderdict = OrderedDict()
            efeat_pre_dim = self.downstream_args["need_extrafeat"][extra_feat_name]["dim"]
            if efeat_pre_dim > 0:
                if extra_feat_name in self.downstream_args["pre_reduction"]:
                    ds_efeat_dim = self.downstream_args["pre_reduction"][extra_feat_name]
                    if self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "S":
                        efeat_redu_and_norm_orderdict["reduction"] = nn.Linear(efeat_pre_dim, ds_efeat_dim)
                    elif self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "E":
                        efeat_redu_and_norm_orderdict["reduction"] = nn.Linear(efeat_pre_dim, ds_efeat_dim)
                    elif self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "P":
                        efeat_redu_and_norm_orderdict["reduction"] = nn.Conv2d(efeat_pre_dim, ds_efeat_dim,
                                                                               kernel_size=1)
                    else:
                        raise Exception("Unknown Extra Feat Type {}".format(extra_feat_name))
                else:
                    ds_efeat_dim = efeat_pre_dim
                # (2) norm
                if efeat_pre_dim > 0:
                    if extra_feat_name in self.downstream_args["pre_normalization"]:
                        norm_type = self.downstream_args["pre_normalization"][extra_feat_name]
                        if norm_type == "LN":
                            efeat_redu_and_norm_orderdict["norm"] = nn.LayerNorm(ds_efeat_dim)
                        elif norm_type == "IN":
                            efeat_redu_and_norm_orderdict["norm"] = nn.InstanceNorm2d(ds_efeat_dim)
                        elif norm_type == "BN":
                            efeat_redu_and_norm_orderdict["norm"] = nn.BatchNorm2d(ds_efeat_dim)
                        else:
                            raise Exception("Unknown Norm Type {} for {}".format(norm_type, extra_feat_name))
                    elif self.downstream_args["pre_normalization"] == "all":
                        if self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "S":
                            efeat_redu_and_norm_orderdict["norm"] = nn.LayerNorm(ds_efeat_dim)
                        elif self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "E":
                            efeat_redu_and_norm_orderdict["norm"] = nn.LayerNorm(ds_efeat_dim)
                        elif self.downstream_args['need_extrafeat'][extra_feat_name]["type"] == "P":
                            efeat_redu_and_norm_orderdict["norm"] = nn.InstanceNorm2d(ds_efeat_dim)
                        else:
                            raise Exception("Unknown Extra Feat Type {}".format(extra_feat_name))
            else:
                ds_efeat_dim = efeat_pre_dim
            # (3) create reduction and norm module
            if efeat_redu_and_norm_orderdict:
                pre_redu_and_norm_modules[extra_feat_name] = nn.Sequential(efeat_redu_and_norm_orderdict)
            # (4) compute feature dim for ds

            self.fuse_dim["ds_extra"][extra_feat_name] = ds_efeat_dim
            if self.downstream_args["need_extrafeat"][extra_feat_name]["type"] == "S":
                self.fuse_dim["ds_extra"]["seqwise"] += ds_efeat_dim
            elif self.downstream_args["need_extrafeat"][extra_feat_name]["type"] == "E":
                self.fuse_dim["ds_extra"]["elewise"] += ds_efeat_dim
            elif self.downstream_args["need_extrafeat"][extra_feat_name]["type"] == "P":
                self.fuse_dim["ds_extra"]["pairwise"] += ds_efeat_dim

        if len(pre_redu_and_norm_modules.keys()) == 0:
            pre_redu_and_norm_modules = {}

        return pre_redu_and_norm_modules

    def get_downstream_input(self, raw_data, upstream_output):
        ds_input = {}

        # basic information
        if "description" in raw_data:
            ds_input["description"] = raw_data["description"]
        if "length" in raw_data:
            ds_input["length"] = raw_data["length"]
        if "string" in raw_data:
            ds_input["string"] = raw_data["string"]
        if "group" in raw_data:
            ds_input["group"] = raw_data["group"]
        if "amask" in raw_data:
            ds_input["amask"] = raw_data["amask"]

        if self.downstream_args["need_token"] == True:
            ds_input["token"] = raw_data["token"]

        if self.downstream_args["need_logit"] == True:
            try:
                ds_input["logit"] = upstream_output["logits"]
            except:
                ds_input["logit"] = None

        # 1.organize embeddings and combine them into a tensor for each model
        # embedding (0, from 1 to layers)
        # actually, the final embedding may have the best meaning
        if self.downstream_args["need_embedding"] != {}:
            ds_input["embedding"] = {}
            for forward_key in upstream_output:
                if ":" in forward_key:
                    model_key, input_name = forward_key.split(":")
                else:
                    continue
                layer_indices = self.downstream_args["need_embedding"][model_key] if model_key in self.downstream_args["need_embedding"] else [0]
                ds_input["embedding"][forward_key] = []
                for layer_index in layer_indices:
                    ds_input["embedding"][forward_key].append(upstream_output[forward_key]["representations"][layer_index])
                # seq: B, L, H -> B, L, layer, H; msa: B, D, L, H -> B, D, L, layer, H
                ds_input["embedding"][forward_key] = torch.stack(ds_input["embedding"][forward_key], dim=-2)

        # 2.organize attentions and combine them into a tensor for each model
        if self.downstream_args["need_attention"] != {}:
            ds_input["attention"] = {}
            for forward_key in upstream_output:
                model_key, input_name = forward_key.split(":")
                layer_indices = self.downstream_args["need_attention"][model_key] if model_key in self.downstream_args["need_attention"] else [0]
                if len(layer_indices) == self.backbone_args[model_key].layers:
                    ds_input["attention"][forward_key] = upstream_output[forward_key]["attentions"]
                elif layer_indices != []:
                    ds_input["attention"][forward_key] = []
                    for layer_index in layer_indices:
                        ds_input["attention"][forward_key].append(upstream_output[forward_key]["attentions"][:, layer_index - 1, ...])
                    ds_input["attention"][forward_key] = torch.stack(ds_input["attention"][forward_key], dim=1)

        # 3.extra features
        if self.downstream_args["need_extrafeat"] != {}:
            ds_input["extrafeat"] = {}
            for efeat_name in self.downstream_args["need_extrafeat"].keys():
                try:
                    ds_input["extrafeat"][efeat_name] = raw_data[efeat_name]
                except:
                    raise Exception("Dataset does not include extra feature {}".format(efeat_name))
        return ds_input

    def fuse_input(self, inputs, combine="concat", embed_preprocess="none", atten_preprocess="none"):
        """
        fuse features for different types (seqwise, elewise, pairwise) rather than fuse all of these
        :param inputs:
        :param out_type:
        :param combine: concat or sum (same shape)?
        :param embed_preprocess: "all", "bos", "mean", or "max"
        :param atten_preprocess: "none", "pwc" (pairwise concat), "apc"
        :return:
        """
        token_dict = inputs["token"]
        seqwise_input = []  # bs, dim
        elewise_input = []  # bs, dim, len,
        pairwise_input = []  # bs, dim, len, len

        if "embedding" in inputs and inputs['embedding'] != {}:
            embedding_dict = inputs["embedding"]
            embeddings = []
            for forward_key in embedding_dict.keys():
                model_key, input_name = forward_key.split(":")
                token = token_dict[forward_key]
                alphabet = self.backbone_alphabet[model_key]
                embedding = embedding_dict[forward_key]    # bs, (depth), seqlen, layers, embed_dim

                if len(embedding.shape) == 5:  # msa
                    embedding = self.msa_depth_reduction(embedding, depth_reduction="first", padding_masks=None)
                    token = token[:, 0, :]

                batch_size, seqlen, layers, embed_dim = embedding.size()
                fuse_dim = layers * embed_dim
                embedding = embedding.view(batch_size, seqlen, fuse_dim)  # bs, len, dim

                # if "embedding" in self.pre_redu_and_norm:
                #     embeddings = self.pre_redu_and_norm["embedding"](embeddings)

                embedding = embedding.permute((0, 2, 1))  # bs, dim, len

                # processing
                if embed_preprocess != "none":
                    if embed_preprocess == "bos":
                        embedding = embedding[:, :, 0]
                    elif embed_preprocess == "mean1":
                        nonpadding_mask = token.ne(alphabet.padding_idx).unsqueeze(dim=-2)
                        embedding = (embedding * nonpadding_mask).sum(dim=-1) / nonpadding_mask.sum(dim=-1)
                    elif embed_preprocess == "mean2":  # except for bos
                        nonpadding_mask = token.ne(alphabet.padding_idx).unsqueeze(dim=-2)
                        nonpadding_mask[:, :, 0] = False  # omit bos
                        embedding = (embedding * nonpadding_mask).sum(dim=-1) / nonpadding_mask.sum(dim=-1)
                    elif embed_preprocess == "mean3":  #
                        nonpadding_mask = token.ne(alphabet.padding_idx).unsqueeze(dim=-2)
                        nonpadding_mask[:, :, 5:] = False  # omit bos
                        embedding = (embedding * nonpadding_mask).sum(dim=-1) / nonpadding_mask.sum(dim=-1)
                    elif embed_preprocess.startswith("pos"):  # pos0 == bos
                        try:
                            pos_index = int(embed_preprocess.replace("pos", ""))
                        except:
                            print("Unknown Pos Index: {}".format(embed_preprocess))
                        embedding = embedding[:, :, pos_index]
                    elif embed_preprocess == "strip":
                        embedding, padding_mask = self.remove_pend_tokens_1d(token, embedding, alphabet)  # remove cls bos eos
                    #
                    # elif embed_preprocess == "keep":
                    #     pass
                    else:
                        raise Exception("Unknown embed type: {}".format(embed_preprocess))
                # else:
                #     embedding, padding_mask = self.remove_pend_tokens_1d(token, embedding, alphabet)  # remove cls bos eos
                embeddings.append(embedding)

            try:
                embeddings = torch.cat(embeddings, dim=1)
            except:
                length_list = [e.shape[-1] for e in embeddings]
                min_len = min(length_list)
                max_len = max(length_list)
                if max_len - min_len <= 1:
                    embeddings = [e[..., :min_len] for e in embeddings]
                    embeddings = torch.cat(embeddings, dim=1)
                else:
                    raise Exception("Embedding shape are too different [{}, {}] to be concatenated".format(min_len, max_len))

            # reduction and normalization
            if "embedding" in self.pre_redu_and_norm:
                if len(embedding.shape) == 3:
                    embeddings = embeddings.permute((0, 2, 1))  # bs, dim, len -> bs, len, dim
                    embeddings = self.pre_redu_and_norm["embedding"](embeddings)
                    embeddings = embeddings.permute((0, 2, 1))
                else:
                    embeddings = self.pre_redu_and_norm["embedding"](embeddings)

            if embed_preprocess != "none" and embed_preprocess != "strip":
                seqwise_input.append(embeddings)
            else:
                elewise_input.append(embeddings)

        if "attention" in inputs:
            attention_dict = inputs["attention"]
            attentions = []
            for forward_key in attention_dict.keys():
                model_key, input_name = forward_key.split(":")
                token = token_dict[forward_key]
                alphabet = self.backbone_alphabet[model_key]
                attention = attention_dict[forward_key]   # bs, layers, (atten_dim), heads, seqlen, seqlen

                if len(attention.shape) == 6:  # isinstance(attention, list):    # blm with additional channel for "type"
                    # attention = torch.stack(attention, dim=1)
                    batch_size, layers, types, heads, seq_q_len, seqlen = attention.size()
                    fuse_dim = layers * types * heads
                    assert seq_q_len - seqlen == 2
                    attention = attention[:, :, :, :, 1:-1, :]
                    # attention = torch.sum(attention, dim=2)
                elif len(attention.shape) == 5:  # esm1b etc.
                    batch_size, layers, heads, seqlen, _ = attention.size()
                    fuse_dim = layers * heads
                else:
                    raise Exception("Unknown attention shape: {}".format(attention.shape))
                attention = attention.view(batch_size, fuse_dim, seqlen, seqlen)

                # if "attention" in self.pre_redu_and_norm:
                #     attention = self.pre_redu_and_norm["attention"](attention)

                attention, padding_mask = self.remove_pend_tokens_2d(token, attention, alphabet)  # remove bos eos
                _, _, seqlen, _ = attention.size()

                # if atten_preprocess == "none":
                #     pass
                # elif atten_preprocess == "pwc":
                #     attention_T = attention.permute(0, 1, 3, 2)
                #     attention = torch.cat([attention, attention_T], dim=1)
                # elif atten_preprocess == "pwa":
                #     attention = (attention + attention.permute(0, 1, 3, 2)) / 2
                # elif atten_preprocess == "apc":
                #     attention = apc(symmetrize(attention))
                # else:
                #     raise Exception("Unknown attention processing type {}".format(atten_preprocess))

                attentions.append(attention)

            # combine embeddings of different models
            attentions = torch.cat(attentions, dim=1)

            # reduction and normalization
            if "attention" in self.pre_redu_and_norm:
                attentions = self.pre_redu_and_norm["attention"](attentions)

            # processing (after reduction)
            if atten_preprocess == "none":
                pass
            elif atten_preprocess == "pwc":
                attentions_T = attentions.permute(0, 1, 3, 2)
                attentions = torch.cat([attentions, attentions_T], dim=1)
            elif atten_preprocess == "pwa":
                attentions = (attentions + attentions.permute(0, 1, 3, 2)) / 2
            elif atten_preprocess == "apc":
                attentions = apc(symmetrize(attentions))
            else:
                raise Exception("Unknown attention processing type {}".format(atten_preprocess))

            pairwise_input.append(attentions)

        if "extrafeat" in inputs and inputs["extrafeat"] != []:
            for extrafeat_key in inputs["extrafeat"].keys():
                extrafeat = inputs["extrafeat"][extrafeat_key]
                if extrafeat_key == "one-hot":
                    if extrafeat_key in self.pre_redu_and_norm and self.pre_redu_and_norm[extrafeat_key]:
                        extrafeat = self.pre_redu_and_norm[extrafeat_key](extrafeat)

                    # efeat_list = []
                    # for model_key in extrafeat.keys():
                    #     token = token_dict[model_key]
                    #     alphabet = self.backbone_alphabet[model_key]
                    #     efeat = extrafeat[model_key].permute((0, 2, 1))
                    #     efeat, _ = self.remove_pend_tokens_1d(token, efeat, alphabet)
                    #     efeat_list.append(efeat)
                    # extrafeat = torch.cat(efeat_list, dim=-1)

                    # extrafeat = extrafeat.permute((0, 2, 1))
                    # extrafeat, _ = self.remove_pend_tokens_1d(token, extrafeat)

                    # maybe need padding
                    if elewise_input != []:
                        if extrafeat.shape[1] == elewise_input[0].shape[-1]:
                            pass
                        elif extrafeat.shape[1] + 1 == elewise_input[0].shape[-1]:
                            extrafeat_mean = torch.zeros_like(extrafeat.mean(dim=1, keepdim=True))
                            extrafeat = torch.cat([extrafeat_mean, extrafeat], dim=1)
                        elif extrafeat.shape[1] + 2 == elewise_input[0].shape[-1]:
                            extrafeat_mean = torch.zeros_like(extrafeat.mean(dim=1, keepdim=True))
                            extrafeat = torch.cat([extrafeat_mean, extrafeat, extrafeat_mean], dim=1)
                        else:
                            raise Exception("Unknown extrafeat shape: {}".format(extrafeat.shape))

                elif extrafeat_key == "msa-cov":
                    extrafeat = extrafeat.permute((0, 3, 1, 2))
                    if extrafeat_key in self.pre_redu_and_norm and self.pre_redu_and_norm[extrafeat_key]:
                        extrafeat = self.pre_redu_and_norm[extrafeat_key](extrafeat)
                else:
                    if extrafeat_key in self.pre_redu_and_norm and self.pre_redu_and_norm[extrafeat_key]:
                        extrafeat = self.pre_redu_and_norm[extrafeat_key](extrafeat)

                if self.downstream_args['need_extrafeat'][extrafeat_key]["type"] == "S":
                    seqwise_input.append(extrafeat)
                elif self.downstream_args['need_extrafeat'][extrafeat_key]["type"] == "E":
                    extrafeat = extrafeat.permute((0, 2, 1))
                    try:
                        if embedding.shape[-1] - extrafeat.shape[-1] == 1:    # need add bos or cls
                            extrafeat = torch.cat([extrafeat[..., 0:1]*0, extrafeat], dim=-1)
                    except:
                        pass
                    elewise_input.append(extrafeat)
                elif self.downstream_args['need_extrafeat'][extrafeat_key]["type"] == "P":
                    if len(extrafeat.shape) == 3:
                        extrafeat = extrafeat.unsqueeze(1)
                    elif len(extrafeat.shape) == 4:
                        extrafeat = extrafeat.permute((0, 3, 1, 2))
                    pairwise_input.append(extrafeat)
                else:
                    raise Exception("Unknown Extra Feat Type {}".format(extrafeat_key))

        if combine == "concat":
            fused_seqwise_input = torch.cat(seqwise_input, dim=1) if seqwise_input != [] else None
            fused_elewise_input = torch.cat(elewise_input, dim=1) if elewise_input != [] else None
            fused_pairwise_input = torch.cat(pairwise_input, dim=1) if pairwise_input != [] else None
        elif combine == "sum":
            try:
                fused_seqwise_input = 0
                for s_i in seqwise_input:
                    fused_seqwise_input += s_i
                fused_elewise_input = 0
                for e_i in elewise_input:
                    fused_elewise_input += e_i
                fused_pairwise_input = 0
                for p_i in pairwise_input:
                    fused_pairwise_input += p_i
            except:
                raise Exception("Combination Type is sum, but their shape are not identical")

        fused_input = {
            "seqwise": fused_seqwise_input,
            "elewise": fused_elewise_input,
            "pairwise": fused_pairwise_input
        }

        return fused_input

    def do_attribution(self, pds, gts, extra_inputs=[], verbose=True):
        if hasattr(self.pre_proj, "do_attribution"):
            attribution, extra_attribution = self.pre_proj.do_attribution(pds, gts, extra_inputs, verbose=verbose)

        # if has sequence embedding, do attribution on sequence embedding
        # if hasattr(self, "seqwise_embed"):
        #     attribution = self.seqwise_embed.do_attribution(pds, gts, extra_inputs, verbose=verbose)
        return attribution, extra_attribution

    @staticmethod
    def remove_pend_tokens_1d(tokens, seqs, alphabet):
        """
        :param tokens:
        :param seqs: must be shape of [B, ..., L]    # seq: [B, L, E]; msa: [B, D, L, E]
        :return:
        """
        padding_masks = tokens.ne(alphabet.padding_idx)
        seqs = seqs * padding_masks.unsqueeze(1)   # 2025.10.10, CJY ensure 0 for padding

        # remove eos token  （suffix first）
        if alphabet.append_eos:     # default is right
            eos_masks = tokens.ne(alphabet.eos_idx)
            eos_pad_masks = (eos_masks & padding_masks).to(seqs)
            seqs = seqs * eos_pad_masks.unsqueeze(1)  # maybe a bug? LLM with eos will set 0 where padding
            if (tokens.ne(alphabet.eos_idx) & tokens.ne(alphabet.padding_idx))[:,-1].sum() == 0:  # eos exists in the end
                seqs = seqs[:, ..., :-1]
                padding_masks = padding_masks[:, ..., :-1]

        # remove cls token
        if alphabet.prepend_cls:    # default is left
            seqs = seqs[:, ..., 1:]
            padding_masks = padding_masks[:, ..., 1:]

        # remove bos token
        if alphabet.prepend_bos:    # default is left
            seqs = seqs[:, ..., 1:]
            padding_masks = padding_masks[:, ..., 1:]

        if not padding_masks.any():
            padding_masks = None

        return seqs, padding_masks

    @staticmethod
    def remove_pend_tokens_2d(tokens, maps, alphabet):
        """
        :param tokens:
        :param maps: shape of [B, ..., L, L]
        :return:
        """
        padding_masks = tokens.ne(alphabet.padding_idx)

        # remove eos token  （suffix first）
        if alphabet.append_eos:  # default is right
            eos_masks = tokens.ne(alphabet.eos_idx)
            eos_pad_masks = (eos_masks & padding_masks).to(maps)
            eos_pad_masks = eos_pad_masks.unsqueeze(-1) * eos_pad_masks.unsqueeze(-2)
            maps = maps * eos_pad_masks.unsqueeze(1)
            maps = maps[:, ..., :-1, :-1]
            padding_masks = padding_masks[:, ..., :-1]

        # remove cls token
        if alphabet.prepend_cls:  # default is left
            maps = maps[:, ..., 1:, 1:]
            padding_masks = padding_masks[:, ..., 1:]

        # remove bos token
        if alphabet.prepend_bos:  # default is left
            maps = maps[:, ..., 1:, 1:]
            padding_masks = padding_masks[:, ..., 1:]

        if not padding_masks.any():
            padding_masks = None

        return maps, padding_masks

    def msa_depth_reduction(self, embeddings, depth_reduction="first", padding_masks=None):
        """
        :param embeddings:  B,
        :param padding_masks:
        :return:
        """
        if depth_reduction == "first":
            embeddings = embeddings[:, 0, ...]
        elif depth_reduction == "mean":
            embeddings = torch.mean(embeddings, dim=1)
        elif depth_reduction == "attention":
            msa_q = self.msa_q_proj(embeddings[:, 0, :, :])  # first query
            msa_k = self.msa_k_proj(embeddings)  # all keys
            if padding_masks is not None:
                # Zero out any padded aligned positions - this is important since
                # we take a sum across the alignment axis.
                msa_q = msa_q * (1 - padding_masks[:, 0, :].unsqueeze(-1).type_as(msa_q))
            depth_attn_weights = torch.einsum("bld,bjld->bj", msa_q, msa_k)
            depth_attn_weights = torch.softmax(depth_attn_weights, dim=1)
            embeddings = torch.sum(embeddings * depth_attn_weights.unsqueeze(-1).unsqueeze(-1), dim=1)
        else:
            raise Exception("Wrong Depth Reduction Type")

        return embeddings

    # commonly used modules
    def create_logistic_regression(self, input_dim):
        proj = nn.Linear(input_dim, 1)
        # default activation is sigmoid
        return proj


    def create_linear(self, input_dim, num_classes, drop=0.):
        proj = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(input_dim, num_classes),
        )

        return proj

    def create_mlp(self, input_dim, num_classes, hidden_dim, drop=0., head_type="mlp", use_spectral_norm=False):
        # proj = nn.Sequential(
        #     nn.Dropout(drop),
        #     nn.Linear(self.input_dim, hidden_dim),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(drop),
        #     nn.Linear(hidden_dim, self.num_classes),
        # )

        from ..layers.modules import RobertaClassificationHead

        proj = RobertaClassificationHead(
            input_dim,
            hidden_dim,
            num_classes,
            drop,
            head_type=head_type,  # linear or mlp
        )

        return proj

    def create_mlp_tanh(self, input_dim, num_classes, hidden_dim, drop=0.):
        proj = nn.Sequential(
            nn.Linear(self.input_dim, self.num_classes), #hidden_dim),
            #nn.ReLU(inplace=True),
            #nn.Dropout(drop),
            #nn.Linear(hidden_dim, self.num_classes),
            #nn.Dropout(drop),
            nn.Tanh(),
        )
        return proj

    def create_mdp(self, input_dim, head_dim, num_heads, output_dim, compute_mean):
        from ..layers.mha_predictor import MultiheadDotProduct
        proj = MultiheadDotProduct(
            embed_in_dim=input_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            out_dim=output_dim,
            compute_mean=compute_mean,
        )
        return proj


    def create_compact_transformer_layer(
            self, input_dim, head_dim, num_heads, out_dim, drop_rate, skip_connect, ffn_type, out_type
    ):
        from ..layers.compact_transformer import CompactMultiheadAttention, CompactTransformerLayer
        proj = CompactTransformerLayer(
            embed_in_dim=input_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            out_dim=out_dim,
            drop_rate=drop_rate,
            skip_connect=skip_connect,
            ffn_type=ffn_type,
            out_type=out_type,
        )
        return proj


    def create_reduce_layer(self, reduction_type="max"):  # max mean
        from ..layers.predictor_utils import ReductionLayer
        proj = ReductionLayer(reduction_type=reduction_type)
        return proj

    def create_adaptive_linear(self, input_dim):
        from ..layers.compact_transformer import AdaptiveLin
        proj = AdaptiveLin(input_dim)
        return proj

    def create_atten_rec_linear(self):
        from ..layers.attenmap_fuser import RecursiveAttentionLayer
        proj = RecursiveAttentionLayer(
            layer_num=len(self.downstream_args['need_attention']),
            layer_dim=self.backbone_args.attention_heads * self.backbone_args.attention_dim_scale
        )
        return proj

    def create_cnn(self, type, input_dim, num_classes, hidden_dim=64, kernal_size=3, num_hidden_blocks=0,
                   pooling="none", conv=None, norm=None, act=None):
        """
        :param type:
        :param input_dim:
        :param num_classes:
        :param hidden_dim:
        :param kernal_size:
        :param num_hidden_blocks:
        :param pooling:
        :return:
        """
        from ..layers.resnet import BasicResBlock_1D, BasicResBlock_2D
        if type == "1d":
            conv = nn.Conv1d if conv is None else conv
            norm = nn.BatchNorm1d if norm is None else norm
            act = nn.ReLU if act is None else act
            hidden_block = BasicResBlock_1D
            if pooling == "max":
                pool = nn.AdaptiveMaxPool1d
            elif pooling == "avg":
                pool = nn.AdaptiveAvgPool1d
        elif type == "2d":
            conv = nn.Conv2d if conv is None else conv
            norm = nn.BatchNorm2d if norm is None else norm
            act = nn.ReLU if act is None else act
            hidden_block = BasicResBlock_2D
            if pooling == "max":
                pool = nn.AdaptiveMaxPool2d
            elif pooling == "avg":
                pool = nn.AdaptiveAvgPool2d
        else:
            raise Exception

        layers = OrderedDict()
        # first layer
        layers["first-layer_conv"] = conv(input_dim, hidden_dim, kernel_size=kernal_size, padding=kernal_size // 2)
        layers["first-layer_norm"] = norm(hidden_dim)
        layers["first-layer_act"] = act(inplace=True)
        # hidden layers
        for layer_i in range(num_hidden_blocks):
            layers["hidden-block_{}".format(layer_i+1)] = hidden_block(inplanes=hidden_dim, planes=hidden_dim,
                                                                       conv_layer=conv, norm_layer=norm, act_layer=act)
            # layers["hidden{}-layer_conv".format(layer_i+1)] = conv(hidden_dim, hidden_dim, kernel_size=kernal_size, padding=kernal_size // 2)
            # layers["hidden{}-layer_norm".format(layer_i+1)] = norm(hidden_dim)
            # layers["hidden{}-layer_act".format(layer_i+1)] = act(inplace=True)
        # last layer
        layers["last-layer_conv"] = conv(hidden_dim, num_classes, kernel_size=1)

        if pooling != "none":
            layers["pooling"] = pool(1)

        proj = nn.Sequential(layers)
        return proj

    def create_resnet2d(self, input_dim, num_classes, hidden_dim=64, num_hidden_blocks = 16):
        from ..layers.resnet import MyBasicResBlock
        from collections import OrderedDict

        first_layer = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
        )

        res_layers = []
        for i in range(num_hidden_blocks):
            dilation = pow(2, (i % 3))
            res_layers.append(MyBasicResBlock(inplanes=hidden_dim, planes=hidden_dim, dilation=dilation))
        res_layers = nn.Sequential(*res_layers)

        final_layer = nn.Conv2d(hidden_dim, num_classes, kernel_size=3, padding=1)  # CJY 2022.12.20  2->1

        layers = OrderedDict()
        layers["first"] = first_layer
        layers["resnet"] = res_layers
        layers["final"] = final_layer

        return nn.Sequential(layers)


class EnsembleDownstreamStreamModule(BaseHead):
    """
    This is the  ensemble downstream module for k-fold
    """

    def __init__(self, downstream_module_dict, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
        super().__init__(downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)
        self.fold_modules = nn.ModuleDict(downstream_module_dict)
        self.num_folds = len(self.fold_modules)

    def forward(self, inputs):
        ensemble_output = None
        for fold_key in self.fold_modules.keys():
            out = self.fold_modules[fold_key](inputs)

            if isinstance(out, dict):
                if ensemble_output is None:
                    ensemble_output = {key: [out[key]] for key in out.keys()}
                else:
                    for key in out.keys():
                        ensemble_output[key].append(out[key])
            else:
                if ensemble_output is None:
                    ensemble_output = [out]
                else:
                    ensemble_output.append(out)

        if isinstance(ensemble_output, dict):
            for key in ensemble_output.keys():
                if key == "attenweight":
                    ensemble_output[key] = torch.stack(ensemble_output[key], dim=-1).mean(dim=-1)  # to be corrected
                else:
                    # print(torch.stack(ensemble_output[key], dim=-1))
                    ensemble_output[key] = torch.stack(ensemble_output[key], dim=-1).mean(dim=-1)
        else:
            ensemble_output = torch.stack(ensemble_output, dim=-1).mean(dim=-1)

        return ensemble_output

    def do_attribution(self, pds, gts, extra_inputs=[], verbose=True):
        ensemble_attribution = []
        for fold_key in self.fold_modules.keys():
            if hasattr(self.fold_modules[fold_key], "do_attribution"):
                # each fold returns (attribution, extra_attribution); keep the
                # per-position attribution and sum it across folds (ensemble).
                attribution, _extra_attribution = self.fold_modules[fold_key].do_attribution(
                    pds, gts, extra_inputs, verbose=False)
                ensemble_attribution.append(attribution)
        ensemble_attribution = torch.stack(ensemble_attribution, dim=-1).sum(dim=-1)

        if verbose:
            summed_attribution = torch.sum(ensemble_attribution, dim=-1)
            print("diff: {}".format(pds - summed_attribution))
        return ensemble_attribution