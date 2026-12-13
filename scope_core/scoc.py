"""Selective Cross-Illumination Object Consistency (SCOC), paper Sec. 4.3.

All functions take row-aligned tensors: row k of the day-view and night-view inputs is the same
annotated paired object (i, o), read from the query that Hungarian matching assigned to it in each
view (pi_i^d(o), pi_i^n(o), Sec. 4.3.1).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .box_ops import cxcywh_to_xyxy, elementwise_giou
from .config import ScocConfig


# ----------------------------------------------------------------------------- prediction level
def relative_class_distribution(logits: Tensor) -> Tensor:
    """p_hat = softmax(a) over the C foreground logits (Sec. 4.3.1)."""
    return F.softmax(logits, dim=-1)


def objectness(logits: Tensor) -> Tensor:
    """s_hat = max_c sigmoid(a_c) in [0, 1] (Eq. (14))."""
    return logits.sigmoid().amax(dim=-1)


def symmetric_kl(logits_p: Tensor, logits_q: Tensor) -> Tensor:
    """D_SKL(p, q) = KL(p||q) + KL(q||p) with p = softmax(logits_p), q = softmax(logits_q).

    Eq. (16). Computed as sum_c (p_c - q_c)(log p_c - log q_c), which is the same
    quantity, is non-negative term by term, and needs no clamping. Natural logarithm (nats).
    """
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    return ((log_p.exp() - log_q.exp()) * (log_p - log_q)).sum(dim=-1)


def prediction_consistency(logits_d: Tensor, logits_n: Tensor, boxes_d: Tensor, boxes_n: Tensor,
                           lambda_b: float = 2.0, lambda_g: float = 0.5, lambda_s: float = 0.5,
                           ) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-object L_pred^pc (Eq. (15)).

    L_pred^pc = D_SKL(p^d, p^n) + lambda_b ||b^d - b^n||_1 + lambda_g (1 - GIoU(b^d, b^n))
                + lambda_s |s^d - s^n|

    ``boxes_*`` are the matched predicted boxes in the detector's normalised (cx, cy, w, h) form;
    the l1 norm is the sum over the four coordinates.
    Returns the per-object loss (N,) and its four unweighted components.
    """
    skl = symmetric_kl(logits_d, logits_n)
    l1 = (boxes_d - boxes_n).abs().sum(dim=-1)
    giou = elementwise_giou(cxcywh_to_xyxy(boxes_d), cxcywh_to_xyxy(boxes_n))
    conf = (objectness(logits_d) - objectness(logits_n)).abs()
    loss = skl + lambda_b * l1 + lambda_g * (1.0 - giou) + lambda_s * conf
    return loss, {"skl": skl, "box_l1": l1, "one_minus_giou": 1.0 - giou, "conf_gap": conf}


# -------------------------------------------------------------------------------- feature level
def infonce_day_to_night(u_d: Tensor, u_n: Tensor, tau: float = 0.1) -> Tensor:
    """Per-object L_roi^pc (Eq. (18)).

    -log( exp(<u_d[k], u_n[k]>/tau) / sum_j exp(<u_d[k], u_n[j]>/tau) ) over the mini-batch B of
    paired objects. The positive is included in the denominator and every other paired object,
    including same-class ones, is a negative (Sec. 4.3.2). ``u_d``/``u_n`` are unit vectors (N, D).
    """
    n = u_d.shape[0]
    if n == 0:
        return u_d.new_zeros(0)
    sim = u_d @ u_n.t() / tau
    return F.cross_entropy(sim, torch.arange(n, device=u_d.device), reduction="none")


# ------------------------------------------------------------------------- selective aggregation
def objectness_gate(logits_d: Tensor, logits_n: Tensor, tau_obj: float = 0.05) -> Tensor:
    """True where the matched query reaches tau_obj in BOTH views (Sec. 4.3.1: below on either view -> v = 0)."""
    return (objectness(logits_d) >= tau_obj) & (objectness(logits_n) >= tau_obj)


def scoc_loss(logits_d: Tensor, logits_n: Tensor, boxes_d: Tensor, boxes_n: Tensor,
              u_d: Tensor, u_n: Tensor, validity: Tensor, cfg: ScocConfig | None = None,
              ) -> tuple[Tensor, dict[str, Tensor]]:
    """L_scoc = (1/|O_p|) sum_{(i,o)} v_{i,o} [ L_pred^pc + alpha L_roi^pc ]  (Eqs. (19)-(20)).

    * ``validity`` is the fixed, detached weight v = q_fid * q_obs of Sec. 4.4 (one value per row).
    * The objectness rule of Sec. 4.3.1 multiplies it by an indicator computed from the current matched
      queries (``cfg.objectness_gate == "online"``); with ``"warmup"`` or ``"off"`` the caller is
      expected to have folded the rule into ``validity`` (or to ignore it).
    * Normalisation is by the number of paired objects |O_p| in the mini-batch, not by sum(v)
      (Sec. 4.3.3); ``cfg.normalize == "validity"`` gives the self-normalised form discussed there.
    """
    cfg = cfg or ScocConfig()
    n = logits_d.shape[0]
    zero = logits_d.sum() * 0.0
    if n == 0:
        return zero, {"scoc": zero.detach(), "num_objects": torch.tensor(0), "mean_validity": zero.detach()}

    v = validity.detach().to(logits_d.dtype)
    if cfg.objectness_gate == "online":
        v = v * objectness_gate(logits_d.detach(), logits_n.detach(), cfg.tau_obj).to(v.dtype)
    elif cfg.objectness_gate not in ("warmup", "off"):
        raise ValueError(f"unknown objectness_gate {cfg.objectness_gate!r}")

    per_object = logits_d.new_zeros(n)
    logs: dict[str, Tensor] = {}
    if cfg.use_pred:
        l_pred, comps = prediction_consistency(logits_d, logits_n, boxes_d, boxes_n,
                                               cfg.lambda_b, cfg.lambda_g, cfg.lambda_s)
        per_object = per_object + l_pred
        logs["pred"] = l_pred.detach().mean()
        logs.update({k: c.detach().mean() for k, c in comps.items()})
    if cfg.use_feat:
        l_roi = infonce_day_to_night(u_d, u_n, cfg.tau)
        if cfg.infonce_symmetric:
            l_roi = 0.5 * (l_roi + infonce_day_to_night(u_n, u_d, cfg.tau))
        per_object = per_object + cfg.alpha * l_roi
        logs["roi"] = l_roi.detach().mean()

    weighted = (v * per_object).sum()
    if cfg.normalize == "count":
        loss = weighted / n
    elif cfg.normalize == "validity":
        loss = weighted / v.sum().clamp(min=1e-12)
    else:
        raise ValueError(f"unknown normalize {cfg.normalize!r}")
    logs.update({"scoc": loss.detach(), "num_objects": torch.tensor(n), "mean_validity": v.mean(),
                 "validity_mass": v.sum()})
    return loss, logs
