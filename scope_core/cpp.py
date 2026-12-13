"""Class-Scale Prototype Propagation (CPP), paper Sec. 4.5.

* one unit prototype per class-scale bin, P_{c,s} on the unit hypersphere      (Eq. (26))
* validity-weighted provisional initialisation from paired embeddings          (Eq. (27))
* normalised EMA refresh from real unpaired objects                            (Eq. (28))
* pull / push loss on real unpaired objects                    (Eqs. (29)-(31))

The memory is a buffer, not a parameter: it is training-only, receives no gradient, and is
discarded with the projection head at inference.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# codes stored in ``PrototypeMemory.init_source``
INIT_NONE, INIT_BIN, INIT_CLASS, INIT_GLOBAL, INIT_RANDOM = 0, 1, 2, 3, 4


def nominal_initial_weight(momentum: float, num_updates: int) -> float:
    """Nominal weight m^t of the provisional direction after t EMA updates (Sec. 4.5).

    With m = 0.99 this is about 6.6e-3 after 500 updates and 4.3e-5 after 1000.
    """
    return float(momentum) ** int(num_updates)


class PrototypeMemory(nn.Module):
    def __init__(self, num_classes: int = 3, num_scales: int = 3, dim: int = 256) -> None:
        super().__init__()
        self.num_classes, self.num_scales, self.dim = num_classes, num_scales, dim
        self.register_buffer("prototypes", torch.zeros(num_classes, num_scales, dim))
        self.register_buffer("init_source", torch.zeros(num_classes, num_scales, dtype=torch.long))
        self.register_buffer("num_updates", torch.zeros(num_classes, num_scales, dtype=torch.long))

    @property
    def initialized(self) -> bool:
        return bool((self.init_source != INIT_NONE).all())

    # ----------------------------------------------------------------- Stage 2: provisional init
    @staticmethod
    def _weighted_mean(mid: Tensor, v: Tensor, mask: Tensor, eps: float) -> Tensor | None:
        """norm( sum_{mask} v * (u_d + u_n)/2 / (sum_{mask} v + eps) )  -- Eq. (27).

        Returns ``None`` when the weighted mean has no direction (the embeddings cancel out), so
        that the caller backs off instead of storing a zero vector as a prototype.
        """
        w = (v * mask.to(v.dtype))
        mean = (w[:, None] * mid).sum(dim=0) / (w.sum() + eps)
        if not bool(torch.isfinite(mean).all()) or float(mean.norm()) < 1e-6:
            return None
        return F.normalize(mean, dim=0, eps=1e-12)

    @torch.no_grad()
    def init_from_pairs(self, u_d: Tensor, u_n: Tensor, validity: Tensor, labels: Tensor, scales: Tensor,
                        eps: float = 1e-6, sparse_min_count: int = 5,
                        generator: torch.Generator | None = None) -> None:
        """Validity-weighted provisional initialisation from the vetted paired objects (Sec. 4.5).

        P_{c,s} <- norm( sum_{Omega_{c,s}} v (u_d + u_n)/2 / (sum_{Omega_{c,s}} v + eps) ),
        Omega_{c,s} = {(i,o): c_{i,o} = c, s_{i,o} = s}.

        "Sparse bins back off to class-only and then global prototypes" (Sec. 4.5): a bin with fewer than
        ``sparse_min_count`` paired objects of positive validity uses the same formula over the whole
        class, and a sparse class uses it over all paired objects. If no paired object has positive
        validity at all the bin gets a random unit vector (implementation detail, not stated in the paper).
        """
        u_d, u_n = u_d.detach().float(), u_n.detach().float()
        v = validity.detach().float().to(u_d.device)
        mid = 0.5 * (u_d + u_n)
        positive = v > 0
        any_mask = torch.ones_like(positive)
        global_ok = bool(positive.any())
        global_proto = self._weighted_mean(mid, v, any_mask, eps) if global_ok else None
        for c in range(self.num_classes):
            in_class = labels == c
            class_ok = int((in_class & positive).sum()) >= sparse_min_count
            class_proto = self._weighted_mean(mid, v, in_class, eps) if class_ok else None
            for s in range(self.num_scales):
                in_bin = in_class & (scales == s)
                bin_proto = (self._weighted_mean(mid, v, in_bin, eps)
                             if int((in_bin & positive).sum()) >= sparse_min_count else None)
                if bin_proto is not None:
                    proto, source = bin_proto, INIT_BIN
                elif class_proto is not None:
                    proto, source = class_proto, INIT_CLASS
                elif global_proto is not None:
                    proto, source = global_proto, INIT_GLOBAL
                else:
                    rand = torch.randn(self.dim, generator=generator)
                    proto, source = F.normalize(rand, dim=0).to(self.prototypes.device), INIT_RANDOM
                self.prototypes[c, s] = proto.to(self.prototypes.device)
                self.init_source[c, s] = source
        self.num_updates.zero_()

    # --------------------------------------------------------------------- Stage 3: EMA refresh
    @torch.no_grad()
    def ema_update(self, u: Tensor, labels: Tensor, scales: Tensor, momentum: float = 0.99) -> None:
        """P_{c,s} <- norm( m P_{c,s} + (1 - m) u_bar_{c,s}^B )  -- Eq. (28).

        ``u_bar`` is the mean unit embedding of the real unpaired objects of bin (c, s) in the current
        batch; bins without objects in the batch are left untouched.
        """
        u = u.detach().float()
        for c in range(self.num_classes):
            for s in range(self.num_scales):
                mask = (labels == c) & (scales == s)
                if not bool(mask.any()):
                    continue
                u_bar = u[mask].mean(dim=0).to(self.prototypes.device)
                mixed = momentum * self.prototypes[c, s] + (1.0 - momentum) * u_bar
                self.prototypes[c, s] = F.normalize(mixed, dim=0, eps=1e-12)
                self.num_updates[c, s] += 1


def cpp_loss(u: Tensor, labels: Tensor, scales: Tensor, prototypes: Tensor, delta: float = 0.5,
             beta: float = 0.3) -> tuple[Tensor, dict[str, Tensor]]:
    """L_cpp over the real unpaired objects O_r (Eqs. (29)-(31)).

        L_pull(u_o) = ||u_o - P_{c,s}||_2^2
        L_push(u_o) = sum_{c' != c} [ delta - ||u_o - P_{c',s}||_2 ]_+^2      (same scale s)
        L_cpp       = (1/|O_r|) sum_o [ L_pull(u_o) + beta L_push(u_o) ]

    Args:
        u: (N, D) unit embeddings of real unpaired objects.
        labels, scales: (N,) class and scale-bin indices.
        prototypes: (C, S, D) prototype memory; treated as a constant.
    """
    zero = u.sum() * 0.0
    n = u.shape[0]
    if n == 0:
        return zero, {"cpp": zero.detach(), "pull": zero.detach(), "push": zero.detach(), "num_objects": torch.tensor(0)}
    protos = prototypes.detach().to(u.dtype)
    same_scale = protos[:, scales, :].permute(1, 0, 2)          # (N, C, D): every class at the object's scale
    dist_sq = (u[:, None, :] - same_scale).pow(2).sum(dim=-1)   # (N, C)
    own = F.one_hot(labels, num_classes=protos.shape[0]).bool()
    pull = dist_sq[own]                                         # ||u - P_{c,s}||^2
    dist = torch.sqrt(dist_sq + 1e-12)                          # raw l2 distance (safe gradient at 0)
    hinge_sq = (delta - dist).clamp(min=0).pow(2)
    push = hinge_sq.masked_fill(own, 0.0).sum(dim=1)            # sum over c' != c
    loss = (pull + beta * push).mean()
    return loss, {"cpp": loss.detach(), "pull": pull.detach().mean(), "push": push.detach().mean(),
                  "num_objects": torch.tensor(n)}
