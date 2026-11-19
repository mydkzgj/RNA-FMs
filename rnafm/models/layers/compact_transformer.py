# encoding: utf-8
"""
Compact Transformer layer and related components.
"""

import math
import torch
import torch.nn as nn
from torch.nn import LayerNorm

class CompactTransformerLayer(nn.Module):
    """
    convert sequence (B, L, D) to pairwise matrix (B, L, L, D)
    """
    def __init__(
            self,
            embed_in_dim,
            head_dim,
            num_heads,
            out_dim: int = 0,
            bias: bool = True,
            drop_rate: float = 0.0,
            skip_connect: bool = False,
            ffn_type: str = "single",  # "single", "multiple",
            out_type: str = "seqwise",  # "seqwise", "elewise", "pairwise"
    ):
        super().__init__()

        self.embed_in_dim = embed_in_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.embed_out_dim = self.head_dim * self.num_heads  # out dim can diff from in dim, skip connection is not necessary
        self.out_dim = out_dim
        self.drop_rate = drop_rate
        self.out_type = out_type
        self.skip_connect = skip_connect
        self.ffn_type = ffn_type
        self.use_moe = True
        self.num_exports = 3

        self.norm_type = "compact"  # pytorch

        # self.pos_layer = PositionalEncoding(d_model=embed_in_dim, dropout=0.0, max_len=2048)

        # self.pre_layer_norm = LayerNorm(self.embed_in_dim, elementwise_affine=False)

        self.self_atten = CompactMultiheadAttention(
            embed_in_dim=embed_in_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            out_dim=0,
            bias=bias,
            drop_rate=drop_rate, # 0, # drop_rate,
            use_rotary_embeddings=False,
        )

        if self.norm_type == "compact":
            self.layer_norm = CompactLayerNorm(embed_in_dim)
        elif self.norm_type == "pytorch":
            self.layer_norm = nn.LayerNorm(embed_in_dim, elementwise_affine=False, bias=False)
        else:
            raise Exception

        if self.out_dim > 0:
            self.dropout = nn.Dropout(drop_rate)
            if self.ffn_type == "single":
                self.ffn = nn.Sequential(
                    nn.Linear(self.embed_in_dim, self.out_dim, bias=bias)
                    #nn.Linear(self.embed_out_dim, self.out_dim, bias=bias) # with v
                )
            elif self.ffn_type == "multiple":
                self.ffn = nn.Sequential(
                    nn.Linear(self.embed_in_dim, self.embed_in_dim, bias=False),
                    nn.LeakyReLU(), #nn.ReLU(),
                    nn.Linear(self.embed_in_dim, self.out_dim, bias=bias),
                )
            elif self.ffn_type == "moe":
                self.ffn = SparseMoE(self.embed_in_dim, self.out_dim, self.num_exports, top_k=2)
            else:
                raise NotImplementedError

    def reset_parameters(self):
        from ..weight_init import weights_init_classifier
        self.self_atten.reset_parameters()
        if self.out_dim > 0:
            self.ffn.apply(weights_init_classifier)
            # self.ffn.apply(weights_init_classifier) if add more, the results will also change # CJy

    def forward(self, input, atten_mask, require_atten=True):
        # input = self.pos_layer(input)
        # input = self.pre_layer_norm(input)
        output, v, atten_weight = self.self_atten(input, atten_mask, require_atten)
        #output1 = output.clone()

        if len(output.shape) == 4:
            output = output.sum(dim=2)

        if self.skip_connect:
            #output += input
            output += input[:, 0:1, :]  # reduce computation

        # self-defined norm, easy to recompute
        if self.norm_type == "compact":
            output, o_mean, o_var = self.layer_norm(output)
        elif self.norm_type == "pytorch":
            output = self.layer_norm(output)
        #output2 = output.clone()

        # if self.skip_connect:    # use this, higher performance
        #     #output += input
        #     output += input[:, 0:1, :] # reduce computation

        if self.out_dim > 0:
            output = self.dropout(output)
            output = self.ffn(output)

        output = output.permute((0, 2, 1))  # B, L, D -> B, D, L

        if self.out_type == "seqwise":
            output = output[:, :, 0]
            # atten_weight = atten_weight[:, :, 0:1, :].mean(dim=1)  # B, H, L, L ->  B, L, L
        elif self.out_type == "elewise":
            pass
        elif self.out_type == "pairwise":
            output = output.unsqueeze(-1)  # B, C, L, 1
            output = (output + output.permute((0, 1, 3, 2))) / 2

        # grad = self.ffn._modules['0'].weight.data / (o_var + 1e-5).sqrt()
        results = {"output": output}

        if require_atten:
            results["atten_weight"] = atten_weight

        return results

    def init_attribution(self):
        self.self_atten.no_pos_aggregation = True
        self.inter_features = []
        self.inter_gradients = []
        self.self_atten.register_forward_hook(self.forward_hook)
        self.init_attribution_flag = True

    def forward_hook(self, module, input, output):
        # if len(self.inter_features) == 1:  # self.num_target_layers:
        #     self.inter_features.clear()
        #
        # self.inter_features.append(output[0])
        if len(self.inter_features) == 3:  # self.num_target_layers:
            self.inter_features.clear()
        self.inter_features = list(output)  # attention, v, atten_weight (B, L, D), (B, L, H, D)), (B, H, L, L)

    def do_attribution(self, pd, gt, extra_inputs=[], verbose=True):
        if not (hasattr(self, "init_attribution_flag") and self.init_attribution_flag == True):
            raise Exception("Doing attribution requires init attribution first by calling self.init_attribution()")

        # grad_outputs = torch.nn.functional.one_hot(anns["pe-cls"].long(), results['pe-cls'].shape[-1]).float()
        grad_outputs = torch.ones_like(pd)
        inter_gradients = torch.autograd.grad(outputs=pd, inputs=self.inter_features[0],
                                              grad_outputs=grad_outputs,  # one_hot_labels,
                                              retain_graph=True)  # , create_graph=True)
        self.inter_gradients = list(inter_gradients)

        v = self.inter_features[1]  # B, L, H, D
        bs, slen, head_num, head_dim = v.size()
        atten_weight = self.inter_features[2]  # B, H, L, L
        gradient = self.inter_gradients[0].view(bs, -1, head_num, head_dim)  # B, L, H*D -> B, L, H, D
        attribution = torch.einsum("bnhd,bmhd,bhmn->bmn", v, gradient.detach(), atten_weight.detach())  # B, qL, kL

        if len(extra_inputs) > 0:
            iters = 1 if self.out_type == "seqwise" else attribution.size(1)
            extra_attribution = []
            for i in range(iters):
                cls_attribution = attribution[:, i, 0]
                cls_grad_outputs = torch.ones_like(cls_attribution)
                extra_gradients = torch.autograd.grad(outputs=cls_attribution, inputs=extra_inputs,
                                                      grad_outputs=cls_grad_outputs,  # one_hot_labels,
                                                      retain_graph=True)
                tmp_extra_attribution = []
                for i in range(len(extra_inputs)):
                    tmp_extra_attribution.append((extra_inputs[i] * extra_gradients[i]).sum(dim=-1, keepdim=True))
                tmp_extra_attribution = torch.cat(tmp_extra_attribution, dim=-1)
                extra_attribution.append(tmp_extra_attribution)
            extra_attribution = torch.stack(extra_attribution, dim=1)
            # extra_attribution = torch.cat([extra_attribution, attribution[:, i, 1:].sum(dim=-1, keepdim=True)], dim=-1)
        else:
            extra_attribution = None

        if self.out_type == "seqwise":  # prediction: C, attribution: B, L, L -> B, (1), L
            attribution = attribution[:, 0, :]
            if extra_attribution is not None:  # None when no extra_inputs are supplied
                extra_attribution = extra_attribution[:, 0, :]
            if verbose:
                summed_attribution = torch.sum(attribution, dim=-1)
                print("all diff: {}".format(pd - summed_attribution))

                if extra_attribution is not None:
                    cls_diff = attribution[:, 0] - extra_attribution.sum(dim=-1)
                    print("cls diff: {}".format(cls_diff))
                    # print("cls diff (ratio): {}".format(cls_diff / attribution[:, 0]))
        elif self.out_type == "elewise":  # prediction: L*C, attribution: B, L, L -> B, L,L
            pass
        elif self.out_type == "pairwise":  # prediction: L*L*C, attribution: B, L, L -> B, L, L
            attribution = (attribution + attribution.permute((0, 2, 1))) / 2
            pass

        return attribution, extra_attribution

class SeqwiseEmbedding(nn.Sequential):
    def __init__(self, feat_in_dim, embed_out_dim):
        super(SeqwiseEmbedding, self).__init__(
            nn.Linear(feat_in_dim, embed_out_dim, bias=False),
            # nn.GELU(),
            CompactLayerNorm(embed_out_dim),
            # nn.LayerNorm(self.pre_input_dim, elementwise_affine=False),
        )

    def init_attribution(self):
        self.inter_features = []
        self.register_forward_hook(self.forward_hook)
        self.init_attribution_flag = True

    def forward_hook(self, module, input, output):
        if len(self.inter_features) == 3:  # self.num_target_layers:
            self.inter_features.clear()
        self.inter_features = list(output)  # attention, v, atten_weight (B, L, D), (B, L, H, D)), (B, H, L, L)

    def do_attribution(self, cls_attribution, extra_inputs=[], verbose=True):
        if not (hasattr(self, "init_attribution_flag") and self.init_attribution_flag == True):
            raise Exception("Doing attribution requires init attribution first by calling self.init_attribution()")


class CompactLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.avg = None
        self.std = None

    def forward(self, input):
        input_mean = input.mean(dim=-1, keepdim=True)   # .detach() # Important, cannot use detach here, this will affect the backward gradient
        input_var = input.var(dim=-1, keepdim=True).detach()
        output = (input - input_mean) / (input_var + 1e-5).sqrt()
        # print(output_mean[:, 0, 0])
        # print(output_var[:, 0, 0])
        # print((output_var + 1e-5).sqrt()[:, 0, 0])

        return output, input_mean, input_var



class CompactMultiheadAttention(nn.Module):
    """
    convert sequence (B, L, D) to pairwise matrix (B, L, L, D)
    """
    def __init__(
        self,
        embed_in_dim,
        head_dim,
        num_heads,
        out_dim: int = 0,
        bias: bool = True,
        drop_rate: float = 0.0,
        use_rotary_embeddings: bool = False,
        enable_v: bool = False,
    ):
        super().__init__()

        self.embed_in_dim = embed_in_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.embed_out_dim = self.head_dim * self.num_heads
        self.out_dim = out_dim
        self.bias = bias
        self.drop_rate = drop_rate
        self.use_rotary_embeddings = use_rotary_embeddings
        self.enable_v = enable_v

        self.no_pos_aggregation = False

        #self.pos_emb = RelPositionalEncoding(max_len=1024, d_model=self.embed_in_dim)
        # from redevelop.model.backbone.biolm.esm.modules import LearnedPositionalEmbedding, SinusoidalPositionalEmbedding
        # self.pos_emb = LearnedPositionalEmbedding(
        #     4096, self.embed_in_dim, padding_idx=1
        # )
        # self.pos_emb = SinusoidalPositionalEmbedding(self.embed_in_dim, padding_idx=1)
        # self.pos_emb = RelativePositionEmbedding()

        # self.alpha = nn.Parameter(torch.tensor([0.0, 0.0, 0.0])).unsqueeze(0).unsqueeze(1).unsqueeze(-1).unsqueeze(-2)

        self.q_proj = nn.Linear(self.embed_in_dim, self.embed_out_dim, bias=bias)
        self.k_proj = nn.Linear(self.embed_in_dim, self.embed_out_dim, bias=bias)
        if self.enable_v:
            self.v_proj = nn.Linear(self.embed_in_dim, self.embed_out_dim, bias=bias)
        self.dropout = nn.Dropout(drop_rate)
        self.qk_same_dim = True
        self.scaling = (self.head_dim ** -0.5) # -0.5  # -1  # -0.5

        if self.out_dim > 0:
            self.o_proj = nn.Linear(self.embed_out_dim, self.num_classes, bias=False)  # if separate forward required, should let bias enable
        else:
            self.o_proj = None

        self.first_sample = None

        # self.length_adjustment = True

    def reset_parameters(self):
        if self.qk_same_dim:
            # Empirically observed the convergence to be much better with
            # the scaled initialization
            nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))
            if self.enable_v:
                nn.init.xavier_uniform_(self.v_proj.weight, gain=1 / math.sqrt(2))
            nn.init.xavier_uniform_(self.q_proj.weight, gain=1 / math.sqrt(2))
        else:
            nn.init.xavier_uniform_(self.k_proj.weight)
            if self.enable_v:
                nn.init.xavier_uniform_(self.v_proj.weight)
            nn.init.xavier_uniform_(self.q_proj.weight)

        # init q with k
        #self.k_proj.weight.data = self.q_proj.weight.data.clone()

        if self.o_proj is not None:
            nn.init.xavier_uniform_(self.o_proj.weight)
            if self.o_proj.bias is not None:
                nn.init.constant_(self.o_proj.bias, 0.0)

        # if self.bias_k is not None:
        #     nn.init.xavier_normal_(self.bias_k)
        # if self.bias_v is not None:
        #     nn.init.xavier_normal_(self.bias_v)

    # def forward(self, input, atten_masks, require_atten=True,):
    #     bs, slen, dim = input.size()
    #
    #     # pos_emb = self.pos_emb(torch.zeros_like(input[:, :, 0]))
    #     # input += pos_emb
    #
    #     if len(atten_masks.shape) == 2:
    #         atten_masks = atten_masks.unsqueeze(1)
    #
    #     atten_weight = 0
    #     all_attention = 0
    #     for i in range(atten_masks.shape[1]):
    #         atten_mask = atten_masks[:, i, :]
    #
    #         dim_valid_mask = ~ ((input * atten_mask.unsqueeze(dim=-1))==0).all(dim=1)
    #         # ((input * atten_mask.unsqueeze(dim=-1))==0).sum(dim=1)[:, :].cpu().detach().numpy()
    #
    #         atten_mask[:, 0] = True
    #
    #         tmp_input = input * atten_mask.unsqueeze(dim=2) * dim_valid_mask.unsqueeze(dim=1)
    #
    #         q = self.q_proj(tmp_input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
    #         k = self.k_proj(tmp_input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
    #         # v = self.v_proj(input).view(bs, slen, self.num_heads, self.head_dim)
    #         # v = input.view(bs, slen, self.num_heads, -1)   # self.head_dim
    #         v = tmp_input.view(bs, slen, 1, -1).expand(-1, -1, self.num_heads, -1)
    #
    #         q *= self.scaling
    #
    #         atten_weight_pre = torch.einsum("bmhd,bnhd->bhmn", q, k)  # B, H, L, L
    #
    #         # length_scaling = (atten_mask.sum(dim=-1, keepdim=True) / 512 + 1).clip(min=1).unsqueeze(-1).unsqueeze(-1)
    #         # atten_weight_pre = atten_weight_pre * length_scaling
    #         # atten_weight_pre = (atten_weight_pre - atten_weight_pre[:, :, 0:1, :].mean(dim=-1).detach()) / atten_weight_pre[:, :, 0:1, :].var(dim=-1).sqrt().detach()
    #
    #         # weighted
    #         utr5_mask = (input[:, :, -11] == 1).unsqueeze(dim=1)
    #         utr5_length = utr5_mask.sum(dim=-1).sum(dim=-1)
    #
    #         utr3_mask = (input[:, :, -10] == 1).unsqueeze(dim=1)
    #         utr3_length = utr3_mask.sum(dim=-1).sum(dim=-1)
    #
    #         cds_mask = (input[:, :, -9] == 1).unsqueeze(dim=1)
    #         cds_length = cds_mask.sum(dim=-1).sum(dim=-1)
    #
    #         # utr5_ratio = (cds_length / utr5_length).unsqueeze(dim=-1).unsqueeze(dim=-1)
    #         # utr3_ratio = (cds_length / utr3_length).unsqueeze(dim=-1).unsqueeze(dim=-1)
    #         # region_weight = utr5_mask * utr5_ratio + cds_mask + utr3_mask * utr3_ratio
    #         # atten_weight_pre = atten_weight_pre * region_weight.unsqueeze(dim=-2)
    #         # print(atten_weight_pre.var(), atten_weight_pre.max())
    #
    #         atten_mask = atten_mask.unsqueeze(1).unsqueeze(-2)  # B, R, L -> B, 1, (R), 1, L
    #
    #         #atten_mask = atten_mask & (~cds_mask.unsqueeze(1)) & (~utr3_mask.unsqueeze(1))
    #
    #         # if len(atten_mask.shape) == 5:
    #         #     atten_weight_pre.unsqueeze_(dim=2)  # B, H, 1, L -> B, H, 1, 1, L
    #         #     atten_weight_pre = atten_weight_pre.repeat(1, 1, atten_mask.shape[2], 1,
    #         #                                                1)  # B, H, 1, 1, L -> B, H, R, 1, L
    #         #
    #         #     # atten_mask = atten_mask.expand(-1, -1, -1, atten_weight_pre.shape[3], -1)
    #         #     atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
    #         #     atten_weight = torch.softmax(atten_weight_pre, dim=-1)
    #         #
    #         #     # mask_weight = (atten_mask * 1.0).mean(dim=-1, keepdim=True)
    #         #     # atten_weight = (atten_weight * mask_weight).sum(dim=2)
    #         #     atten_weight = atten_weight.mean(dim=2)
    #         # else:
    #         #     atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
    #         #     atten_weight = torch.softmax(atten_weight_pre, dim=-1)  # B, H, L, L
    #
    #         atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
    #         atten_weight += torch.softmax(atten_weight_pre, dim=-1)  # B, H, L, L
    #
    #         # valid_v
    #         # valid_v = torch.einsum("bmhd,bnhd->bhmn", v, v) > 1
    #         # atten_mask = atten_mask & valid_v
    #
    #         # fill -inf
    #         # atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
    #
    #         # atten_weight1 = torch.softmax(atten_weight_pre.masked_fill(~utr5_mask.unsqueeze(2), float("-inf")), dim=-1)
    #         # atten_weight2 = torch.softmax(atten_weight_pre.masked_fill(~cds_mask.unsqueeze(2), float("-inf")), dim=-1)
    #         # atten_weight3 = torch.softmax(atten_weight_pre.masked_fill(~utr3_mask.unsqueeze(2), float("-inf")), dim=-1)
    #         # atten_weight = (atten_weight1 + atten_weight2 + atten_weight3) / 3
    #
    #         # atten_weight = torch.softmax(atten_weight_pre, dim=-1)     # B, H, L, L
    #         # print(atten_weight.max())
    #
    #         if self.no_pos_aggregation:
    #             attention = torch.einsum("bnhd,bhmn->bhdmn", v, atten_weight)  # .sum(dim=-1)  # B, H, D, L, L
    #             attention = attention.permute((0, 3, 4, 1, 2))  # B, H, D, L, L -> B, L, L, H, D
    #             # attention = attention.reshape(bs, slen, slen, -1)
    #         else:
    #             attention = torch.einsum("bnhd,bhmn->bhdm", v, atten_weight)  # B, H, D, L
    #             attention = attention.permute((0, 3, 1, 2))  # B, H, D, L -> B, L, H, D
    #             # attention = attention.reshape(bs, slen, -1)
    #
    #         attention = attention.mean(dim=-2)
    #
    #         all_attention += attention
    #
    #     #atten_weight = self.dropout(atten_weight)  # why dropout will change the prob slightly?
    #
    #     # agg weight
    #     cls_weight = atten_weight[:, :, 0, 0]
    #     utr5_weight = (atten_weight[:, :, 0] * utr5_mask).sum(dim=-1)
    #     utr3_weight = (atten_weight[:, :, 0] * utr3_mask).sum(dim=-1)
    #     cds_weight = (atten_weight[:, :, 0] * cds_mask).sum(dim=-1)
    #     all_weight = cls_weight + utr5_weight + utr3_weight + cds_weight
    #
    #     # print("atten weight: max {}, mean {}".format(atten_weight[:, :, 0].max(), atten_weight[:, :, 0].mean()))
    #     # print("cls: {}".format(cls_weight.T))
    #     # print("utr5 {}: {}".format(utr5_length, utr5_weight.T))
    #     # print("cds {}: {}".format(cds_length, cds_weight.T))
    #     # print("utr3 {}: {}".format(utr3_length, utr3_weight.T))
    #
    #     # atten_mean = attention.mean(dim=-1, keepdim=True)
    #     # atten_var = attention.var(dim=-1, keepdim=True)
    #     # attention = (attention - atten_mean) / (atten_var + 1e-5).sqrt()
    #
    #     if self.out_dim > 0:
    #         output = self.o_proj(attention)  # B, L, C
    #     else:
    #         output = all_attention  # B, L, D
    #
    #     return output, atten_weight

    def forward(self, input, atten_mask, require_atten=True,):
        bs, slen, dim = input.size()

        # atten_scales = [1, 3, 1]  # utr5, cds, utr3

        # pseudo_token = torch.ones_like(input[:, :, 0])
        # pseudo_token[atten_mask] = 0
        # pos_emb = self.pos_emb(pseudo_token)
        # pos_emb[:,0,:] = 0
        # input += pos_emb * 0.2

        # replace cls with mean 2025.11.18
        # input[:, 0, :] = input[:, 1:, :].mean(dim=1)

        # avoid cls as value
        # atten_mask[:, 0] = False

        if len(atten_mask.shape) == 3:
            atten_weight_pre = 0
            for i in range(atten_mask.shape[1]):
                a_mask = atten_mask[:, i, :]
                d_mask = ~ ((input * a_mask.unsqueeze(dim=-1)) == 0).all(dim=1)
                #q = self.q_proj(input * d_mask.unsqueeze(dim=1)).view(bs, slen, self.num_heads, self.head_dim)   # B, L, H, D
                q = self.q_proj(input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
                k = self.k_proj(input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
                q *= self.scaling # * atten_scales[i]
                # q *= 1 / d_mask.sum(dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
                atten_weight_pre += torch.einsum("bmhd,bnhd->bhmn", q, k) * a_mask.unsqueeze(dim=1).unsqueeze(dim=2)  # B, H, L, L
        else:
            q = self.q_proj(input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
            k = self.k_proj(input).view(bs, slen, self.num_heads, self.head_dim)  # B, L, H, D
            q *= self.scaling
            # length adjustment
            # if self.length_adjustment:
            #     length_scaling = torch.log(atten_mask.sum(dim=-1, keepdim=True)).clip(min=1).unsqueeze(-1).unsqueeze(-1)
            #     q *= length_scaling

            atten_weight_pre = torch.einsum("bmhd,bnhd->bhmn", q, k)  # B, H, L, L

        #atten_weight_pre = atten_weight_pre[:, :, 0:1, :]  # reduce memory

        # length_scaling = (atten_mask.sum(dim=-1, keepdim=True) / 512 + 1).clip(min=1).unsqueeze(-1).unsqueeze(-1)
        # atten_weight_pre = atten_weight_pre * length_scaling
        # atten_weight_pre = (atten_weight_pre - atten_weight_pre[:, :, 0:1, :].mean(dim=-1).detach()) / atten_weight_pre[:, :, 0:1, :].var(dim=-1).sqrt().detach()

        # weighted
        # utr5_mask = (input[:, :, -11] == 1).unsqueeze(dim=1)
        # utr5_length = utr5_mask.sum(dim=-1).sum(dim=-1)
        #
        # utr3_mask = (input[:, :, -10] == 1).unsqueeze(dim=1)
        # utr3_length = utr3_mask.sum(dim=-1).sum(dim=-1)
        #
        # cds_mask = (input[:, :, -9] == 1).unsqueeze(dim=1)
        # cds_length = cds_mask.sum(dim=-1).sum(dim=-1)

        # utr5_ratio = (cds_length / utr5_length).unsqueeze(dim=-1).unsqueeze(dim=-1)
        # utr3_ratio = (cds_length / utr3_length).unsqueeze(dim=-1).unsqueeze(dim=-1)
        # region_weight = utr5_mask * utr5_ratio + cds_mask + utr3_mask * utr3_ratio
        #atten_weight_pre = atten_weight_pre * region_weight.unsqueeze(dim=-2)
        #print(atten_weight_pre.var(), atten_weight_pre.max())

        atten_mask = atten_mask.unsqueeze(1).unsqueeze(-2)  # B, R, L -> B, 1, (R), 1, L

        # atten_mask = atten_mask & (~cds_mask.unsqueeze(1)) & (~utr3_mask.unsqueeze(1))

        if len(atten_mask.shape) == 5:
            atten_weight_pre.unsqueeze_(dim=2)  # B, H, 1, L -> B, H, 1, 1, L
            atten_weight_pre = atten_weight_pre.repeat(1, 1, atten_mask.shape[2], 1, 1)  # B, H, 1, 1, L -> B, H, R, 1, L

            # atten_weight_pre *= (atten_mask.sum(dim=-1, keepdim=True) / 512).clip(min=1)

            # atten_mask = atten_mask.expand(-1, -1, -1, atten_weight_pre.shape[3], -1)
            atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
            atten_weight = torch.softmax(atten_weight_pre, dim=-1)

            # mask_weight = (atten_mask * 1.0).mean(dim=-1, keepdim=True)
            # atten_weight = (atten_weight * mask_weight).sum(dim=2)
            atten_weight = atten_weight.mean(dim=2)  # B, H, R, L, L -> B, H, L, L
        else:
            atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))
            atten_weight = torch.softmax(atten_weight_pre, dim=-1)  # B, H, L, L

        # valid_v
        # valid_v = torch.einsum("bmhd,bnhd->bhmn", v, v) > 1
        # atten_mask = atten_mask & valid_v

        # fill -inf
        #atten_weight_pre.masked_fill_(~atten_mask, float("-inf"))

        # atten_weight1 = torch.softmax(atten_weight_pre.masked_fill(~utr5_mask.unsqueeze(2), float("-inf")), dim=-1)
        # atten_weight2 = torch.softmax(atten_weight_pre.masked_fill(~cds_mask.unsqueeze(2), float("-inf")), dim=-1)
        # atten_weight3 = torch.softmax(atten_weight_pre.masked_fill(~utr3_mask.unsqueeze(2), float("-inf")), dim=-1)
        # atten_weight = (atten_weight1 + atten_weight2 + atten_weight3) / 3

        # atten_weight = torch.softmax(atten_weight_pre, dim=-1)     # B, H, L, L
        #print(atten_weight.max())

        atten_weight = self.dropout(atten_weight)   # why dropout will change the prob slightly?

        # agg weight
        # cls_weight = atten_weight[:, :, 0, 0]
        # utr5_weight = (atten_weight[:, :, 0] * utr5_mask).sum(dim=-1)
        # utr5_weight_max = (atten_weight[:, :, 0] * utr5_mask).max(dim=-1)[0]
        # utr5_weight_mean = (atten_weight[:, :, 0] * utr5_mask).mean(dim=-1)
        # utr5_weight_var = (atten_weight[:, :, 0] * utr5_mask).var(dim=-1).sqrt()
        # utr3_weight = (atten_weight[:, :, 0] * utr3_mask).sum(dim=-1)
        # utr3_weight_max = (atten_weight[:, :, 0] * utr3_mask).max(dim=-1)[0]
        # utr3_weight_mean = (atten_weight[:, :, 0] * utr3_mask).mean(dim=-1)
        # utr3_weight_var = (atten_weight[:, :, 0] * utr3_mask).var(dim=-1).sqrt()
        # cds_weight = (atten_weight[:, :, 0] * cds_mask).sum(dim=-1)
        # cds_weight_max = (atten_weight[:, :, 0] * cds_mask).max(dim=-1)[0]
        # cds_weight_mean = (atten_weight[:, :, 0] * cds_mask).mean(dim=-1)
        # cds_weight_var = (atten_weight[:, :, 0] * cds_mask).var(dim=-1).sqrt()
        # all_weight = cls_weight + utr5_weight + utr3_weight + cds_weight
        #
        # print("atten weight: max {}, mean {}".format(atten_weight[:, :, 0].max(), atten_weight[:, :, 0].mean()))
        # print("cls: {}".format(cls_weight.T))
        # print("utr5 {}: {} {} {} {}".format(utr5_length, utr5_weight.T, utr5_weight_max.T, utr5_weight_mean.T, utr5_weight_var.T))
        # print("cds {}: {} {} {} {}".format(cds_length, cds_weight.T, cds_weight_max.T, cds_weight_mean.T, cds_weight_var.T))
        # print("utr3 {}: {} {} {} {}".format(utr3_length, utr3_weight.T, utr3_weight_max.T, utr3_weight_mean.T, utr3_weight_var.T))

        if self.enable_v:
            v = self.v_proj(input).view(bs, slen, self.num_heads, self.head_dim)
            attention = torch.einsum("bnhd,bhmn->bhdm", v, atten_weight)  # B, H, D, L
            attention = attention.permute((0, 3, 1, 2))  # B, H, D, L -> B, L, H, D
            attention = attention.reshape(bs, slen, -1) # B, L, H*D
        else: # H=1
            # v = input.view(bs, slen, self.num_heads, -1)   # self.head_dim
            v = input.view(bs, slen, 1, -1) # .expand(-1, -1, self.num_heads, -1)
            atten_weight = atten_weight.mean(dim=1, keepdim=True)
            attention = torch.einsum("bnhd,bhmn->bhdm", v, atten_weight)  # B, H=1, D, L
            attention = attention.permute((0, 3, 1, 2))  # B, H, D, L -> B, L, H=1, D
            attention = attention.squeeze(dim=-2)  # B, L, D

        # if self.no_pos_aggregation:
        #     attention = torch.einsum("bnhd,bhmn->bhdmn", v, atten_weight[:, :, 0:1, :].detach())  # .sum(dim=-1)  # B, H, D, L, L.   CJY detach attention weights to obatin grad for inputs
        #     attention = attention.permute((0, 3, 4, 1, 2))  # B, H, D, L, L -> B, L, L, H, D
        #     if self.enable_v:
        #         attention = attention.reshape(bs, 1, slen, -1)  # 1 head with v
        # else:
        #     attention = torch.einsum("bnhd,bhmn->bhdm", v, atten_weight)  # B, H, D, L
        #     attention = attention.permute((0, 3, 1, 2))    # B, H, D, L -> B, L, H, D
        #     if self.enable_v:
        #         attention = attention.reshape(bs, slen, -1)  # 1 head with v

        # if self.enable_v == False:
        #     attention = attention.mean(dim=-2)
        # attention = attention.reshape(bs, slen, -1)  # 1 head with v

        # atten_mean = attention.mean(dim=-1, keepdim=True)
        # atten_var = attention.var(dim=-1, keepdim=True)
        # attention = (attention - atten_mean) / (atten_var + 1e-5).sqrt()

        if self.out_dim > 0:
            output = self.o_proj(attention)   # B, L, C
        else:
            output = attention   # B, L, D

        return output, v, atten_weight

class AdaptiveLin(nn.Module):
    def __init__(self, inplanes):
        super().__init__()
        self.kernal_size = 3
        self.medium_dim = 64
        self.weight_estimater = nn.Sequential(
            nn.Conv2d(inplanes, self.medium_dim, kernel_size=1),
            nn.BatchNorm2d(self.medium_dim),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, self.medium_dim, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            nn.BatchNorm2d(self.medium_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.medium_dim, inplanes, kernel_size=self.kernal_size, padding=self.kernal_size // 2),
            #nn.BatchNorm2d(self.medium_dim),
            #nn.ReLU(inplace=True),
            #nn.Softmax(dim=1)
        )

    def forward(self, input):
        weight = self.weight_estimater(input)
        output = torch.sum(weight * input, dim=1, keepdim=True)

        return output