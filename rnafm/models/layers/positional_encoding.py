from torch import nn
from torch import Tensor
import torch


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: Tensor) -> Tensor:
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


# mine BLM
class RelativePositionEmbedding(torch.nn.Module):
    """
    relative position, concat with attention weight
    """

    def __init__(self, max_position: int = 1024, kernel_size: int = -1, *_, **__):
        super().__init__()

        q_pos = torch.arange(0, max_position).unsqueeze(dim=1)
        k_pos = torch.arange(0, max_position).unsqueeze(dim=0)
        relative_pos = (k_pos - q_pos)/(max_position - 1)

        self.register_buffer("relative_pos", relative_pos)

        self.kernel_size = 0 # 11  #5  #-1   #kernel_size
        if self.kernel_size > 0:
            self.fuse_type = "conv"
            if self.kernel_size % 2 != 1:
                raise Exception("Unsupported Kernel Size")
        else:
            self.fuse_type = "linear"

        if self.fuse_type == "linear":
            self.fuse_proj = torch.nn.Sequential(
                torch.nn.Linear(2, 1),
            )
        elif self.fuse_type == "conv":
            self.fuse_proj = torch.nn.Sequential(
                torch.nn.Conv1d(2, 1, kernel_size=self.kernel_size, padding=self.kernel_size//2, bias=False),
            )
        else:
            raise Exception

        # CJY trainable version (failed)
        #self.inv_freq = torch.nn.Parameter(torch.Tensor(inv_freq))

    def forward(self, atten_weight_pos_free) -> torch.Tensor:
        inf_mask = atten_weight_pos_free.isinf()

        #atten_weight_pos_free[inf_mask] = 0
        atten_weight_pos_free.masked_fill_(inf_mask, 0)

        batch_size, q_len, k_len = atten_weight_pos_free.size()
        relative_pos = self.relative_pos[:q_len, :k_len].repeat(batch_size, 1, 1)
        if self.fuse_type == "linear":
            lw_attention_weight = torch.stack([atten_weight_pos_free, relative_pos], dim=-1)
            lw_attention_weight = self.fuse_proj(lw_attention_weight).squeeze(dim=-1)
        elif self.fuse_type == "conv":
            lw_attention_weight = torch.stack([atten_weight_pos_free, relative_pos], dim=2)
            bs_head, row_num, c_num, col_num = lw_attention_weight.size()
            lw_attention_weight = lw_attention_weight.view((-1, c_num, col_num))
            lw_attention_weight = self.fuse_proj(lw_attention_weight).squeeze(dim=1)
            lw_attention_weight = lw_attention_weight.view((bs_head, row_num, col_num))
        else:
            raise Exception

        #lw_attention_weight[inf_mask] = float("-inf")
        lw_attention_weight.masked_fill_(inf_mask, float("-inf"))

        return lw_attention_weight

# fairseq
class RelPositionalEncoding(nn.Module):
    """Relative positional encoding module (new implementation).

    Args:
        d_model: Embedding dimension.
        dropout_rate: Dropout rate.
        max_len: Maximum input length.
    """

    def __init__(self, max_len, d_model):
        """Construct an PositionalEncoding object."""
        super(RelPositionalEncoding, self).__init__()
        self.d_model = d_model
        self.pe = None
        self.extend_pe(torch.tensor(0.0).expand(1, max_len))

    def extend_pe(self, x):
        """Reset the positional encodings."""
        if self.pe is not None:
            # self.pe contains both positive and negative parts
            # the length of self.pe is 2 * input_len - 1
            if self.pe.size(1) >= x.size(1) * 2 - 1:
                if self.pe.dtype != x.dtype or self.pe.device != x.device:
                    self.pe = self.pe.to(dtype=x.dtype, device=x.device)
                return
        # Suppose `i` means to the position of query vecotr and `j` means the
        # position of key vector. We use position relative positions when keys
        # are to the left (i>j) and negative relative positions otherwise (i<j).
        pe_positive = torch.zeros(x.size(1), self.d_model)
        pe_negative = torch.zeros(x.size(1), self.d_model)
        position = torch.arange(0, x.size(1), dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / self.d_model)
        )
        pe_positive[:, 0::2] = torch.sin(position * div_term)
        pe_positive[:, 1::2] = torch.cos(position * div_term)
        pe_negative[:, 0::2] = torch.sin(-1 * position * div_term)
        pe_negative[:, 1::2] = torch.cos(-1 * position * div_term)

        # Reserve the order of positive indices and concat both positive and
        # negative indices. This is used to support the shifting trick
        # as in https://arxiv.org/abs/1901.02860
        pe_positive = torch.flip(pe_positive, [0]).unsqueeze(0)
        pe_negative = pe_negative[1:].unsqueeze(0)
        pe = torch.cat([pe_positive, pe_negative], dim=1)
        self.pe = pe.to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor):
        """Add positional encoding.
        Args:
            x : Input tensor T X B X C.
        Returns:
            torch.Tensor: Encoded tensor T X B X C.

        """
        x = x.transpose(0, 1)  # Change TBC to BTC
        self.extend_pe(x)
        pos_emb = self.pe[
            :,
            self.pe.size(1) // 2 - x.size(1) + 1 : self.pe.size(1) // 2 + x.size(1),
        ]
        pos_emb = pos_emb.transpose(0, 1)  # change to TBC
        return pos_emb