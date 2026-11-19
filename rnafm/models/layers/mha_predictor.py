import torch
from torch import nn
from torch.nn import LayerNorm


class MultiheadDotProduct(nn.Module):
    """
    convert sequence (B, L, D) to pairwise matrix (B, L, L, D)
    """
    def __init__(
        self,
        embed_in_dim,
        head_dim,
        num_heads,
        symmetric: bool = True,
        out_dim: int = 0,
        bias: bool = True,
        compute_mean: str = "product",
    ):
        super().__init__()

        self.embed_in_dim = embed_in_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.embed_out_dim = self.head_dim * self.num_heads
        self.map_out_dim = out_dim

        self.symmetric = symmetric

        self.layernorm = LayerNorm(self.embed_in_dim)

        self.q_proj = nn.Linear(self.embed_in_dim, self.embed_out_dim, bias=bias)
        self.k_proj = nn.Linear(self.embed_in_dim, self.embed_out_dim, bias=bias)

        if self.map_out_dim > 0:
            self.o_proj = nn.Linear(self.num_heads, self.map_out_dim, bias=bias)

        #self.post_batchnorm = nn.BatchNorm2d(self.num_heads)

        self.compute_mean = compute_mean

    def forward(self, input):
        bs, slen, dim = input.size()
        input = self.layernorm(input)

        q = self.q_proj(input).view(bs, slen, self.num_heads, self.head_dim)
        k = self.k_proj(input).view(bs, slen, self.num_heads, self.head_dim)

        if self.compute_mean == "product":
            dot_product = torch.einsum("bmhd,bnhd->bmnh", q, k)     #torch.bmm(q, k.transpose(1, 2))
        elif self.compute_mean == "sum":
            dot_product = q.unsqueeze(dim=2) + k.unsqueeze(dim=1)
            dot_product = dot_product.sum(-1)

        if self.map_out_dim > 0:
            output = self.o_proj(dot_product).permute((0, 3, 1, 2))
        else:
            output = dot_product.permute((0, 3, 1, 2))

        #output = self.post_batchnorm(output)

        if self.symmetric == True:
            output = (output + output.permute((0, 1, 3, 2))) / 2

        return output
