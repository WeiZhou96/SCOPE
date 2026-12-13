"""Overall training objective, paper Sec. 4.6.

    L     = L_det + lambda_1 L_scoc + lambda_2 L_cpp                       (Eq. (32))
    L_det = L_det^{r,d} + L_det^{r,n} + L_det^{p,d} + L_det^{p,n}          (Eq. (33))

``ScopeAuxiliary`` owns the two training-only structures (projection head g and prototype memory P).
It is a separate module on purpose: the detector's own ``state_dict`` never contains them, so the
deployed model is the unchanged base detector (Sec. 4.1 and Algorithm 1).
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .config import ScopeConfig
from .cpp import PrototypeMemory, cpp_loss
from .interface import MatchedObjects
from .projection import ProjectionHead
from .scoc import scoc_loss


class ScopeAuxiliary(nn.Module):
    """Projection head + class-scale prototype memory; discarded after training."""

    def __init__(self, cfg: ScopeConfig, feature_dim: Optional[int] = None) -> None:
        super().__init__()
        p = cfg.projection
        self.projection = ProjectionHead(feature_dim or p.in_dim, p.hidden_dim, p.out_dim, p.bias)
        self.prototypes = PrototypeMemory(cfg.cpp.num_classes, cfg.cpp.num_scales, p.out_dim)


class ScopeCriterion(nn.Module):
    def __init__(self, aux: ScopeAuxiliary, cfg: ScopeConfig) -> None:
        super().__init__()
        self.aux = aux
        self.cfg = cfg

    def embed(self, features: Tensor) -> Tensor:
        """u = g(z)/||g(z)||_2 (Eq. (17))."""
        return self.aux.projection(features)

    def scoc(self, pair_day: MatchedObjects, pair_night: MatchedObjects, validity: Tensor) -> tuple[Tensor, dict]:
        """L_scoc on the paired stream (Sec. 4.3)."""
        if pair_day.num != pair_night.num or not torch.equal(pair_day.labels, pair_night.labels):
            raise ValueError("the two views of the paired stream must list the same objects in the same order")
        u_d, u_n = self.embed(pair_day.features), self.embed(pair_night.features)
        return scoc_loss(pair_day.logits, pair_night.logits, pair_day.boxes, pair_night.boxes, u_d, u_n,
                         validity, self.cfg.scoc)

    def cpp(self, real: MatchedObjects) -> tuple[Tensor, dict, Tensor]:
        """L_cpp on the real unpaired objects (Sec. 4.5). Also returns the detached embeddings that the
        EMA refresh consumes after the parameter update (Algorithm 1)."""
        u = self.embed(real.features)
        loss, logs = cpp_loss(u, real.labels, real.scales, self.aux.prototypes.prototypes,
                              self.cfg.cpp.delta, self.cfg.cpp.beta)
        return loss, logs, u.detach()

    def detection(self, stream_losses: dict[str, Optional[Tensor]]) -> Tensor:
        """L_det: the sum of the per-stream detection losses, "each averaged over its own stream batch" (Sec. 4.6)."""
        terms = [loss for loss in stream_losses.values() if loss is not None]
        if not terms:
            raise ValueError("no detection loss was provided")
        return torch.stack([t.reshape(()) for t in terms]).sum()

    def total(self, det: Tensor, scoc: Optional[Tensor] = None, cpp: Optional[Tensor] = None) -> Tensor:
        """L = L_det + lambda_1 L_scoc + lambda_2 L_cpp (Eq. (32))."""
        loss = det
        if scoc is not None:
            loss = loss + self.cfg.objective.lambda1 * scoc
        if cpp is not None:
            loss = loss + self.cfg.objective.lambda2 * cpp
        return loss
