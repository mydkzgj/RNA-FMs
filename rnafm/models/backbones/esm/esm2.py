# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Union
import torch
import torch.nn as nn

#from fairseq.models.biolm import esm
#from redevelop.model.backbone.biolm import esm
#import rnafm.backbones as esm
from rnafm.data import Alphabet
from rnafm.models.layers import ContactPredictionHead, ESM1bLayerNorm, RobertaLMHead, TransformerLayer

# FSDP CJY at 2023.5.22

# CJY add cnn head processor for a k-mer processing, suitable for mRNA codon
class Kmer_CNN_Head(nn.Module):
    def __init__(self, in_channel, out_base_channel, kernel_sizes=[3], encode_type="direct"):
        super().__init__()
        self.in_channel = in_channel
        self.out_base_channel = out_base_channel
        self.kernel_sizes = kernel_sizes
        self.encode_type = encode_type

        self.kmer_channel = 0
        header_list = []
        for ks in self.kernel_sizes:
            if self.encode_type == "direct":
                out_channel = ks * self.out_base_channel
            elif self.encode_type == "separate":
                out_channel = self.out_base_channel
            else:
                raise Exception("Wrong Encoding Type for Kmer-Header!")

            header_list.append(
                nn.Conv1d(
                    self.in_channel,
                    out_channel,
                    kernel_size=ks,
                    padding=ks // 2,
                    bias=False,
                )
            )
            self.kmer_channel += ks * self.out_base_channel
        self.headers = nn.ModuleList(header_list)

        self.reduction_channel = self.in_channel - self.kmer_channel
        self.reduction = nn.Linear(self.in_channel, self.reduction_channel)


    def forward(self, init_embedding):
        bs, length, init_dim = init_embedding.shape
        init_embedding_permuted = torch.permute(init_embedding, (0, 2, 1))   # B, L, C -> B, C, L for CNN module
        out_embeddings = []
        for header_idx, header in enumerate(self.headers):
            ks = self.kernel_sizes[header_idx]
            out_embedding = header(init_embedding_permuted)    # B, C, L

            #out_embedding = out_embedding.clone()
            #print(out_embedding1[:, :, 0:3])
            #a = torch.cat([out_embedding1[:, :, 0], out_embedding1[:, :, 1], out_embedding1[:, :, 2]], dim=1)
            #b = torch.cat([out_embedding1[:, :, 1], out_embedding1[:, :, 4], out_embedding1[:, :, 7]], dim=1)

            if self.encode_type == "separate":
                # remainder = ks - length % ks if length % ks != 0 else 0
                # if remainder != 0:
                #     out_embedding = torch.nn.functional.pad(
                #         out_embedding, pad=(0, remainder), mode='constant', value=0,
                #     )
                separate_embeddings = []
                start_pos = ks // 2
                for i in range(ks):
                    index_list = list(range(i + start_pos, length, ks))
                    sample_length = len(index_list)
                    sample_embedding = out_embedding[:, :, index_list]     # B, C, sL
                    sample_embedding = sample_embedding.unsqueeze(-1).expand((bs, self.out_base_channel, sample_length, ks)).reshape(bs, self.out_base_channel, -1)  # B, C, sL*ks
                    remainder = max(length - (i + sample_embedding.shape[-1]), 0)
                    sample_embedding = torch.nn.functional.pad(sample_embedding, pad=(i, remainder), mode='constant', value=0,)[:, :, :length]
                    separate_embeddings.append(sample_embedding)
                out_embedding = torch.cat(separate_embeddings, dim=1)

            out_embedding = torch.permute(out_embedding, (0, 2, 1))  # B, C, L -> B, L, C
            out_embeddings.append(out_embedding)
        out_embeddings = torch.cat(out_embeddings, dim=2)

        reduced_embeddings = self.reduction(init_embedding)
        out_embeddings = torch.cat([reduced_embeddings, out_embeddings], dim=2)

        return out_embeddings


class ESM2(nn.Module):
    def __init__(
        self,
        num_layers: int = 33,
        embed_dim: int = 1280,
        attention_heads: int = 20,
        alphabet: Union[Alphabet, str] = "ESM-1b",
        token_dropout: bool = True,
        # kmer_head_dim: int = 640,    # CJY add cnn head processor for a 3-mer processing, suitable for mRNA codon
        ffn_embed_dim: int = -1,  # CJY
    ):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.ffn_embed_dim = ffn_embed_dim if ffn_embed_dim > 0 else embed_dim * 4
        if not isinstance(alphabet, Alphabet):
            alphabet = Alphabet.from_architecture(alphabet)
        self.alphabet = alphabet
        self.alphabet_size = len(alphabet)
        self.padding_idx = alphabet.padding_idx
        self.mask_idx = alphabet.mask_idx
        self.cls_idx = alphabet.cls_idx
        self.eos_idx = alphabet.eos_idx
        self.prepend_bos = alphabet.prepend_bos
        self.num_prepend_toks = alphabet.num_prepend_toks
        self.append_eos = alphabet.append_eos
        self.token_dropout = token_dropout
        # self.kmer_head_dim = kmer_head_dim   # CJY add cnn head processor for a 3-mer processing, suitable for mRNA codon

        self._init_submodules()

    def _init_submodules(self):
        self.embed_scale = 1
        self.embed_tokens = nn.Embedding(
            self.alphabet_size,
            self.embed_dim,
            padding_idx=self.padding_idx,
        )

        # CJY add cnn head processor for a 3-mer processing, suitable for mRNA codon
        # if self.kmer_head_dim > 0:
        #     self.kmer_head = Kmer_CNN_Head(self.embed_dim, self.kmer_head_dim, kernel_sizes=[3], encode_type="separate")
        # else:
        #     self.kmer_head = None

        self.layers = nn.ModuleList(
            [
                TransformerLayer(
                    self.embed_dim,
                    self.ffn_embed_dim,  # 4 * self.embed_dim,
                    self.attention_heads,
                    add_bias_kv=False,
                    use_esm1b_layer_norm=True,
                    use_rotary_embeddings=True,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.contact_head = ContactPredictionHead(
            self.num_layers * self.attention_heads,
            self.num_prepend_toks,
            self.append_eos,
            eos_idx=self.eos_idx,
        )
        self.emb_layer_norm_after = ESM1bLayerNorm(self.embed_dim)

        self.lm_head = RobertaLMHead(
            embed_dim=self.embed_dim,
            output_dim=self.alphabet_size,
            weight=self.embed_tokens.weight,
        )

    # CJY at 2023.5.18 add masked_tokens for lm_head
    def forward(self, tokens, repr_layers=[], need_head_weights=False, return_contacts=False, masked_tokens=None, **kwargs):  # CJY add masked_tokens=None
        if return_contacts:
            need_head_weights = True

        assert tokens.ndim == 2
        padding_mask = tokens.eq(self.padding_idx)  # B, T

        x = self.embed_scale * self.embed_tokens(tokens)  # B, L, D

        # CJY add cnn head processor for a 3-mer processing, suitable for mRNA codon
        # if self.kmer_head is not None:
        #     x = self.kmer_head(x)    # B, L, D

        if self.token_dropout:
            x.masked_fill_((tokens == self.mask_idx).unsqueeze(-1), 0.0)
            # x: B x T x C
            mask_ratio_train = 0.15 * 0.8
            src_lengths = (~padding_mask).sum(-1)
            mask_ratio_observed = (tokens == self.mask_idx).sum(-1).to(x.dtype) / src_lengths
            x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]

        if padding_mask is not None:
            x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

        repr_layers = set(repr_layers)
        hidden_representations = {}
        if 0 in repr_layers:
            hidden_representations[0] = x

        if need_head_weights:
            attn_weights = []

        # (B, T, E) => (T, B, E)
        x = x.transpose(0, 1)

        if not padding_mask.any():
            padding_mask = None

        for layer_idx, layer in enumerate(self.layers):
            x, attn = layer(
                x,
                self_attn_padding_mask=padding_mask,
                need_head_weights=need_head_weights,
            )
            if (layer_idx + 1) in repr_layers:
                hidden_representations[layer_idx + 1] = x.transpose(0, 1)
            if need_head_weights:
                # (H, B, T, T) => (B, H, T, T)
                attn_weights.append(attn.transpose(1, 0))

        x = self.emb_layer_norm_after(x)
        x = x.transpose(0, 1)  # (T, B, E) => (B, T, E)

        # last hidden representation should have layer norm applied
        if (layer_idx + 1) in repr_layers:
            hidden_representations[layer_idx + 1] = x
        #x = self.lm_head(x)
        x = self.lm_head(x, masked_tokens)  # CJY at add masked_tokens for lm_head

        result = {"logits": x, "representations": hidden_representations}
        if need_head_weights:
            # attentions: B x L x H x T x T
            attentions = torch.stack(attn_weights, 1)
            if padding_mask is not None:
                attention_mask = 1 - padding_mask.type_as(attentions)
                attention_mask = attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)
                attentions = attentions * attention_mask[:, None, None, :, :]
            result["attentions"] = attentions
            if return_contacts:
                contacts = self.contact_head(tokens, attentions)
                result["contacts"] = contacts

        return result

    def predict_contacts(self, tokens):
        return self(tokens, return_contacts=True)["contacts"]

    @classmethod
    def from_data(cls, model_data, theme="protein"):
        """Construct model + alphabet from a raw checkpoint dict and return (model, alphabet, state_dict)."""
        import re
        from rnafm.data import Alphabet

        def upgrade_state_dict(state_dict):
            prefixes = ["encoder.sentence_encoder.", "encoder."]
            pattern = re.compile("^" + "|".join(prefixes))
            return {pattern.sub("", k): v for k, v in state_dict.items()}

        cfg = model_data["cfg"]["model"]
        state_dict = upgrade_state_dict(model_data["model"])
        alphabet = Alphabet.from_architecture("ESM-1b", theme)
        model = cls(
            num_layers=cfg.encoder_layers,
            embed_dim=cfg.encoder_embed_dim,
            attention_heads=cfg.encoder_attention_heads,
            alphabet=alphabet,
            token_dropout=cfg.token_dropout,
        )
        return model, alphabet, state_dict
