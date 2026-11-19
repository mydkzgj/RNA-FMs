# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

from argparse import Namespace

import torch

from rnafm.data import Alphabet
from rnafm.models.backbones import (
    _find_backbone_architecture,
    register_backbone,
    register_backbone_architecture,
)
from rnafm.models.backbones.combined import CombinedBackbone


@register_backbone("mRNA-EAF")
class mRNA_Embedding_Assembly_Framework(CombinedBackbone):
    """Assemble segment-level backbone embeddings into mRNA embeddings."""

    @classmethod
    def build_backbone(cls, args, task=None):
        combined_model, alphabet_dict, inputmap = CombinedBackbone.build_combined_backbone(
            args.backbone_names,
            args.backbone_combination,
        )

        model = cls(
            combined_model.name_list,
            args.backbone_combination,
            combined_model.module_dict,
            alphabet_dict,
        )
        mrna_alphabet = Alphabet(
            standard_toks=("A", "U", "G", "C"),
            prepend_toks=("<cls>", "<pad>", "<eos>", "<unk>"),
            append_toks=(),
            prepend_cls=True, prepend_bos=False, append_eos=False,
        )
        mrna_alphabet.theme = "r-seq"
        mrna_alphabet.k_mer = 1
        alphabet_dict["mRNA"] = mrna_alphabet
        inputmap["mRNA"] = ["r-seq#mrna"]
        model.inputs = inputmap
        model.alphabet_dict = alphabet_dict
        model.alphabet = alphabet_dict["mRNA"]
        return model

    @classmethod
    def load_model_and_alphabet(cls, backbone_name, backbone_inputs=None, **kwargs):
        args = Namespace(backbone_name=backbone_name, backbone_inputs=backbone_inputs)
        arch_fn = _find_backbone_architecture(backbone_name)
        if arch_fn is None:
            raise NotImplementedError(f"Unknown mRNA assembly architecture: {backbone_name}")
        arch_fn(args)
        for key, value in kwargs.items():
            setattr(args, key, value)
        model = cls.build_backbone(args)
        return model, model.alphabet_dict

    def __init__(self, name_list, combination, module_dict, alphabet_dict):
        super().__init__(name_list, combination, module_dict, alphabet_dict)
        self._init_mrna_combination_args(combination)

    def _init_mrna_combination_args(self, combination):
        self.args["combination"] = Namespace()
        self.args["combination"].embedding_dim_scale = 1
        self.args["combination"].attention_dim_scale = 1
        self.args["combination"].layers = 1
        self.args["combination"].embed_dim = 0
        self.args["combination"].attention_heads = 0

        embed_dim_list = []
        attention_heads_list = []
        for name in self.name_list:
            model_key = name.split(":")[0]
            if ":" in name:
                input_names = name.split(":")[1].split(",")
                num_input = sum(
                    1 for inp in input_names
                    if inp.startswith("r-seq#5utr") or inp.startswith("r-seq#3utr")
                    or inp.startswith("r-seq#utr") or inp.startswith("p-seq")
                    or inp in ("r-seq#cds", "r-seq#cds-c")
                )
            else:
                num_input = 1
            self.args["combination"].embed_dim += num_input * self.args[model_key].embed_dim
            self.args["combination"].attention_heads += num_input * self.args[model_key].attention_heads
            embed_dim_list.append(self.args[model_key].embed_dim)
            attention_heads_list.append(self.args[model_key].attention_heads)

        self.vertical_combine_type = "sequential"
        self.align_with_src_mrna = True
        if "_" in combination:
            for opt in combination.split("_"):
                if opt == "mRNA":
                    continue
                if opt.startswith("V>"):
                    value = opt[2:]
                    if value == "p":
                        self.vertical_combine_type = "parallel"
                        self.args["combination"].embed_dim = max(embed_dim_list)
                        self.args["combination"].attention_heads = max(attention_heads_list)
                    elif value == "s":
                        self.vertical_combine_type = "sequential"
                    else:
                        raise NotImplementedError(f"Unknown vertical combine type: {value}")
                elif opt.startswith("H>"):
                    value = opt[2:]
                    if value == "a":
                        self.align_with_src_mrna = True
                    elif value == "u":
                        self.align_with_src_mrna = False
                    else:
                        raise NotImplementedError(f"Unknown horizontal combine type: {value}")
                else:
                    raise NotImplementedError(f"Unknown option: {opt}")
        print("mRNA combination: vertical_combine_type={}, align_with_src_mrna={}".format(
            self.vertical_combine_type, self.align_with_src_mrna))
        self.args["combination"].name = combination

    def forward(self, x, inputmap=None, *args, **kwargs):
        if inputmap is None:
            inputmap = self.inputs
        results = super().forward(x, inputmap, *args, **kwargs)
        return self._combine_mrna(x, results)

    def _combine_mrna(self, x, results):
        mRNA_seqments_avail = {"5utr": False, "cds": False, "3utr": False}
        emb_5utr_dict = {"cls": [], "seq": []}
        emb_cds_dict  = {"cls": [], "seq": []}
        emb_3utr_dict = {"cls": [], "seq": []}
        pos_append_5utr = 0
        pos_prepend_3utr = 0
        model_key_5utr = None

        for forward_key in results:
            model_key, input_name = forward_key.split(":")
            input_token = x[forward_key]
            last_layer = self.args[model_key].layers
            alphabet = self.alphabet_dict[model_key]

            if input_name.startswith("r-seq#5utr"):
                emb_5utr = results[forward_key]["representations"][last_layer]
                emb_5utr_cls, emb_5utr_seqs = self.split_mRNA_embedding(input_token, emb_5utr, alphabet)
                emb_5utr_dict["cls"].append(emb_5utr_cls)
                emb_5utr_dict["seq"].append(emb_5utr_seqs)
                pos_append_5utr = int(input_name.replace("r-seq#5utr-e", "")) if "5utr-e" in input_name else 0
                mRNA_seqments_avail["5utr"] = True
                model_key_5utr = model_key

            elif input_name.startswith("r-seq#cds") or input_name.startswith("p-seq"):
                if input_name in ("r-seq#cds", "p-seq"):
                    emb_cds = results[forward_key]["representations"][last_layer]
                    emb_cds_cls, emb_cds_seqs = self.split_mRNA_embedding(
                        input_token, emb_cds, alphabet, repeat=self.align_with_src_mrna)
                elif input_name in ("r-seq#cds-c", "p-seq#c"):
                    left_key  = forward_key.replace("-c", "-l").replace("p-seq#c", "p-seq#l")
                    right_key = forward_key.replace("-c", "-r").replace("p-seq#c", "p-seq#r")
                    if left_key in results and right_key in results:
                        emb_c = results[forward_key]["representations"][last_layer]
                        emb_l = results[left_key]["representations"][last_layer]
                        emb_r = results[right_key]["representations"][last_layer]
                        cls_c, seqs_c = self.split_mRNA_embedding(input_token,  emb_c, alphabet)
                        cls_l, seqs_l = self.split_mRNA_embedding(x[left_key],  emb_l, alphabet)
                        cls_r, seqs_r = self.split_mRNA_embedding(x[right_key], emb_r, alphabet)
                        emb_cds_cls = cls_c + cls_l + cls_r
                        emb_cds_seqs = [
                            torch.stack([l, c, r], dim=1).reshape(-1, c.shape[-1])
                            for l, c, r in zip(seqs_l, seqs_c, seqs_r)
                        ]
                    else:
                        emb_cds = results[forward_key]["representations"][last_layer]
                        emb_cds_cls, emb_cds_seqs = self.split_mRNA_embedding(
                            input_token, emb_cds, alphabet, repeat=self.align_with_src_mrna)
                else:
                    continue
                emb_cds_dict["cls"].append(emb_cds_cls)
                emb_cds_dict["seq"].append(emb_cds_seqs)
                mRNA_seqments_avail["cds"] = True

            elif input_name.startswith("r-seq#3utr"):
                emb_3utr = results[forward_key]["representations"][last_layer]
                emb_3utr_cls, emb_3utr_seqs = self.split_mRNA_embedding(input_token, emb_3utr, alphabet)
                emb_3utr_dict["cls"].append(emb_3utr_cls)
                emb_3utr_dict["seq"].append(emb_3utr_seqs)
                pos_prepend_3utr = int(input_name.replace("r-seq#3utr-e", "")) if "3utr-e" in input_name else 0
                mRNA_seqments_avail["3utr"] = True

            elif input_name.startswith("r-seq#utr"):
                emb_utr = results[forward_key]["representations"][last_layer]
                emb_utr_cls, emb_5utr_seqs, emb_3utr_seqs = self.split_mRNA_mixed_utr_embedding(
                    input_token, emb_utr, alphabet)
                emb_5utr_dict["cls"].append(emb_utr_cls)
                emb_5utr_dict["seq"].append(emb_5utr_seqs)
                pos_append_5utr = int(input_name.replace("r-seq#5utr-e", "")) if "5utr-e" in input_name else 0
                mRNA_seqments_avail["5utr"] = True
                emb_3utr_dict["cls"].append(None)
                emb_3utr_dict["seq"].append(emb_3utr_seqs)
                pos_prepend_3utr = int(input_name.replace("r-seq#3utr-e", "")) if "3utr-e" in input_name else 0
                mRNA_seqments_avail["3utr"] = True

        if not (mRNA_seqments_avail["5utr"] and mRNA_seqments_avail["cds"] and mRNA_seqments_avail["3utr"]):
            dim_diff = self.args['combination'].embed_dim - emb_5utr.shape[-1]
            if self.alphabet_dict[model_key_5utr].append_eos:
                emb_mrna = torch.nn.functional.pad(emb_5utr[:, :-1, :], (0, dim_diff), value=0)
            else:
                emb_mrna = torch.nn.functional.pad(emb_5utr, (0, dim_diff), value=0)
            return {"mRNA:r-seq#mrna": {"representations": {0: emb_mrna}}}

        emb_5utr_cls, emb_5utr_seqs = self.assemble_segment_embeddings(emb_5utr_dict)
        emb_cds_cls,  emb_cds_seqs  = self.assemble_segment_embeddings(emb_cds_dict)
        emb_3utr_cls, emb_3utr_seqs = self.assemble_segment_embeddings(emb_3utr_dict)

        if self.vertical_combine_type == "sequential":
            parts = [emb_5utr_cls, emb_cds_cls]
            if emb_3utr_cls is not None:
                parts.append(emb_3utr_cls)
            emb_mrna_cls = torch.cat(parts, dim=-1)
        else:
            parts = [emb_5utr_cls, emb_cds_cls]
            if emb_3utr_cls is not None:
                parts.append(emb_3utr_cls)
            max_dim = max(p.shape[-1] for p in parts)
            emb_mrna_cls = sum(
                torch.nn.functional.pad(p, (0, max_dim - p.shape[-1]), value=0) for p in parts)

        batch_size = emb_mrna_cls.shape[0]
        mrna_len_list = []
        mrna_info = []
        for i in range(batch_size):
            emb_5utr_len, emb_5utr_dim = emb_5utr_seqs[i].shape
            emb_cds_len,  emb_cds_dim  = emb_cds_seqs[i].shape
            emb_3utr_len, emb_3utr_dim = emb_3utr_seqs[i].shape
            emb_mrna_len = emb_5utr_len + emb_cds_len + emb_3utr_len - pos_append_5utr - pos_prepend_3utr

            if self.vertical_combine_type == "sequential":
                emb_mrna_dim = emb_5utr_dim + emb_cds_dim + (emb_3utr_dim if emb_3utr_cls is not None else 0)
                d5s, d5e = 0, emb_5utr_dim
                dcs, dce = d5e, d5e + emb_cds_dim
                d3s, d3e = (dce, dce + emb_3utr_dim) if emb_3utr_cls is not None else (d5s, d5e)
            else:
                emb_mrna_dim = max(emb_5utr_dim, emb_cds_dim, emb_3utr_dim)
                d5s, d5e = 0, emb_5utr_dim
                dcs, dce = 0, emb_cds_dim
                d3s, d3e = 0, emb_3utr_dim

            s5, e5 = 0, emb_5utr_len
            sc, ec = e5 - pos_append_5utr, e5 - pos_append_5utr + emb_cds_len
            s3, e3 = ec - pos_prepend_3utr, ec - pos_prepend_3utr + emb_3utr_len

            mrna_len_list.append(emb_mrna_len)
            mrna_info.append({
                "5utr": (s5, e5, d5s, d5e),
                "cds":  (sc, ec, dcs, dce),
                "3utr": (s3, e3, d3s, d3e),
            })

        max_mrna_length = max(mrna_len_list)
        emb_mrna_seq = torch.zeros((batch_size, max_mrna_length, emb_mrna_dim)).to(emb_mrna_cls)
        combo_key = 'mRNA:r-seq#mrna'
        for i in range(batch_size):
            info = mrna_info[i]
            emb_mrna_seq[i, info["5utr"][0]:info["5utr"][1], info["5utr"][2]:info["5utr"][3]] = emb_5utr_seqs[i]
            emb_mrna_seq[i, info["cds"][0]:info["cds"][1],   info["cds"][2]:info["cds"][3]]   = emb_cds_seqs[i]
            emb_mrna_seq[i, info["3utr"][0]:info["3utr"][1], info["3utr"][2]:info["3utr"][3]] = emb_3utr_seqs[i]
            x[combo_key][i, info["5utr"][0] + 1:info["5utr"][1] + 1] = 5
            x[combo_key][i, info["cds"][0]  + 1:info["cds"][1]  + 1] = 6
            x[combo_key][i, info["3utr"][0] + 1:info["3utr"][1] + 1] = 7
            x[combo_key][i, info["3utr"][1] + 1:] = -1

        emb_mrna = torch.cat([emb_mrna_cls, emb_mrna_seq], dim=1)
        if x[combo_key].shape[1] >= emb_mrna.shape[1]:
            x[combo_key] = x[combo_key][:, :emb_mrna.shape[1]]
        else:
            raise Exception
        return {"mRNA:r-seq#mrna": {"representations": {0: emb_mrna}}}

    def split_mRNA_embedding(self, input_token, embedding, alphabet, repeat=False):
        with_cls = alphabet.prepend_bos or alphabet.prepend_cls
        emb_cls = embedding[:, 0:1, :] if with_cls else embedding[:, 0:1, :] * 0
        seq_mask = (
            (input_token != alphabet.cls_idx) &
            (input_token != alphabet.bos_idx) &
            (input_token != alphabet.padding_idx)
        )
        if alphabet.theme != "p-seq":
            seq_mask = seq_mask & (input_token != alphabet.eos_idx)
        emb_seqs = []
        for i in range(seq_mask.shape[0]):
            emb_seq = embedding[i][seq_mask[i], :]
            if (alphabet.k_mer == 3 or alphabet.theme == "p-seq") and repeat:
                emb_dim = emb_seq.shape[-1]
                emb_seq = emb_seq.repeat((1, 3)).view(-1, emb_dim)
            emb_seqs.append(emb_seq)
        return emb_cls, emb_seqs

    def split_mRNA_mixed_utr_embedding(self, input_token, embedding, alphabet, repeat=False):
        with_cls = alphabet.prepend_bos or alphabet.prepend_cls
        emb_utr_cls = embedding[:, 0:1, :] if with_cls else embedding[:, 0:1, :] * 0
        seq_mask = (
            (input_token != alphabet.cls_idx) &
            (input_token != alphabet.bos_idx) &
            (input_token != alphabet.padding_idx)
        )
        if alphabet.theme != "p-seq":
            seq_mask = seq_mask & (input_token != alphabet.eos_idx)
        eos_split_pos = (input_token == alphabet.eos_idx).nonzero()
        emb_5utr_seqs, emb_3utr_seqs = [], []
        for i in range(seq_mask.shape[0]):
            if eos_split_pos.shape[0] == embedding.shape[0]:
                split_pos = eos_split_pos[i, 1]
            else:
                split_pos = eos_split_pos[i * 2, 1]
            emb_5utr_seqs.append(embedding[i, :split_pos][seq_mask[i, :split_pos], :])
            emb_3utr_seqs.append(embedding[i, split_pos:][seq_mask[i, split_pos:], :])
        return emb_utr_cls, emb_5utr_seqs, emb_3utr_seqs

    def assemble_segment_embeddings(self, emb_dict):
        try:
            emb_cls = torch.cat(emb_dict["cls"], dim=-1)
        except Exception:
            emb_cls = None
        num_model  = len(emb_dict["seq"])
        num_sample = len(emb_dict["seq"][0])
        if num_model > 0:
            emb_seqs = [
                torch.cat([emb_dict["seq"][j][i] for j in range(num_model)], dim=-1)
                for i in range(num_sample)
            ]
        else:
            emb_seqs = emb_dict["seq"][0]
        return emb_cls, emb_seqs


@register_backbone_architecture("mRNA-EAF", "mRNA-FMs")
def mrna_fms(args):
    args.backbone_names = [
        "RNA-FM:r-seq#5utr,r-seq#3utr",
        "CDS-FM:r-seq#cds",
    ]
    args.backbone_combination = "mRNA"
