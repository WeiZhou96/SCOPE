"""Projection head shared by SCOC and CPP (paper Sec. 4.2, Eq. (13))."""
from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class ProjectionHead(nn.Module):
    """g(z) = W2 ReLU(W1 z), followed by l2 normalisation.

    W1 in R^{D_h x D_z}, W2 in R^{D x D_h}; D_h = 512 and D = 256 (Sec. 6.3). The equation carries no
    bias term, so ``bias=False`` is the default. The head is training-only and discarded at inference.
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 512, out_dim: int = 256, bias: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=bias)

    def raw(self, z: Tensor) -> Tensor:
        """g(z) before normalisation."""
        return self.fc2(F.relu(self.fc1(z)))

    def forward(self, z: Tensor) -> Tensor:
        """u = g(z) / ||g(z)||_2 (Eq. (17))."""
        return F.normalize(self.raw(z), p=2, dim=-1, eps=1e-12)
