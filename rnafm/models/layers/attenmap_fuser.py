from torch import nn

class RecursiveAttentionLayer(nn.Module):
    """
    take into attention maps from all layers. From bottom to top, recursively combine attention maps
    with a single Linear & a RelU
    """

    def __init__(self, layer_num, layer_dim):
        super().__init__()
        self.layer_num = layer_num
        self.layer_dim = layer_dim

        # if layer_dim > 1:
        #     self.dim_fuse_layer = nn.Sequential(
        #         nn.Linear(self.layer_dim, 1),
        #         #nn.ReLU(),
        #     )
        # else:
        #     self.dim_fuse_layer = None

        self.rec_layers = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * layer_dim, layer_dim), nn.LayerNorm(layer_dim), nn.ReLU()) for i in range(self.layer_num-1)]
        )
        self.last_linear = nn.Linear(layer_dim, 1)

    def forward(self, input):
        batch_size, seqlen, seqlen, fused_dim = input.size()   # layers * types * heads
        input = input.view(batch_size, seqlen, seqlen, self.layer_num, -1)

        # if self.dim_fuse_layer:
        #     input = self.dim_fuse_layer(input).squeeze(-1)

        combined_layer = 0
        for i in range(self.layer_num-1):
            if i == 0:
                current_two_layer = input[..., 0:2, :].view(batch_size, seqlen, seqlen, -1)
                combined_layer = self.rec_layers[i](current_two_layer)
            else:
                current_two_layer = torch.cat([combined_layer, input[..., i+1: i+2, :].view(batch_size, seqlen, seqlen, -1)], dim=-1)
                combined_layer = self.rec_layers[i](current_two_layer)

        output_layer = self.last_linear(combined_layer)

        return output_layer