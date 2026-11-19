# encoding: utf-8
"""
Utility modules shared across downstream predictors.
"""

import torch
import torch.nn as nn


class APC_Norm(nn.Module):
    def __init__(self, affine=False):
        super().__init__()
        self.affine = affine
        if affine:
            self.alpha = nn.Parameter(torch.ones(1, 1, 1, 1))
            self.beta = nn.Parameter(torch.zeros(1, 1, 1, 1))

    def forward(self, x):
        a1 = x.sum(-1, keepdims=True)
        a2 = x.sum(-2, keepdims=True)
        a12 = x.sum((-1, -2), keepdims=True)
        avg = a1 * a2
        avg.div_(a12)
        out = x - avg.detach()
        if self.affine:
            out = out * self.alpha + self.beta
        return out


class ReductionLayer(nn.Module):
    """Reduce multi-layer attention maps to 1 layer via mean or max."""
    def __init__(self, reduction_type="mean"):
        super().__init__()
        self.reduction_type = reduction_type
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        if self.reduction_type == "mean":
            out = x.mean(dim=1, keepdim=True)
        elif self.reduction_type == "max":
            out = x.max(dim=1, keepdim=True)[0]
        out = out.permute(0, 2, 3, 1)
        out = self.linear(out)
        return out.permute(0, 3, 1, 2)
