"""Paired Detection Consistency (PDC), paper Sec. 5 and Appendix C.5.

    PDC      = 1 - (1/|O_p^test|) sum_{(i,o)} min(1, Delta_{i,o})                          (Eq. (34))
    Delta    = w_c D_SKL(p^d, p^n) + w_b (1 - IoU(b^d, b^n)) + w_s |s^d - s^n|
    PDC      = (1 - rho_fail) (1 - mean clipped Delta over jointly available objects)      (Eq. (35))

An object whose matched query is below tau_obj on either view "receives Delta = 1" (Sec. 5.1); it is
counted as unavailable, never as stable, also when it is missed in both views (Sec. 5.1).

Row k of every day/night input is the same annotated object, read from the query matched to it in
each view ("the same Hungarian matching as training", Sec. 5.1; the two views are matched to the ground
truth independently, Appendix C.5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .box_ops import cxcywh_to_xyxy, elementwise_iou, pairwise_iou
from .config import PdcConfig
from .data import PairBatch
from .interface import gather_matched
from .matching import match_by_box_overlap
from .scoc import objectness, symmetric_kl


# ----------------------------------------------------------------------------------- components
def jensen_shannon(logits_p: Tensor, logits_q: Tensor) -> Tensor:
    """Jensen-Shannon divergence (nats, bounded by ln 2) of the two softmax distributions.

    Bounded replacement of the symmetric KL in the robustness variant of Appendix C.5.
    """
    log_p, log_q = F.log_softmax(logits_p, dim=-1), F.log_softmax(logits_q, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    log_m = torch.log((0.5 * (p + q)).clamp(min=1e-38))
    return 0.5 * (p * (log_p - log_m)).sum(-1) + 0.5 * (q * (log_q - log_m)).sum(-1)


def temperature_scale(logits: Tensor, temperature: float) -> Tensor:
    """Night-stream reparameterisation a -> a / T of Proposition 1 (Sec. 3.2) and Appendix C.1."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


@dataclass
class PDCResult:
    pdc: float
    num_objects: int
    availability_day: float      # A^d
    availability_night: float    # A^n
    availability_joint: float    # A^dn = 1 - rho_fail
    rho_fail: float
    stability: float             # 1 - mean clipped Delta among jointly available objects
    mean_clipped_discrepancy: float  # 1 - PDC ("clipped total" of Table 14)
    component_means: dict = field(default_factory=dict)  # unclipped, over jointly available objects
    component_p90: dict = field(default_factory=dict)
    clip_active_fraction: float = 0.0  # share of jointly available objects with Delta > clip
    per_object: Optional[Tensor] = None  # the per-object contribution min(clip, Delta) (1 if unavailable)
    available_joint: Optional[Tensor] = None
    delta_unclipped: Optional[Tensor] = None


def paired_discrepancy(logits_d: Tensor, logits_n: Tensor, boxes_d: Tensor, boxes_n: Tensor,
                       weights: Sequence[float] = (1 / 3, 1 / 3, 1 / 3), divergence: str = "skl",
                       ) -> tuple[Tensor, dict[str, Tensor]]:
    """Unclipped Delta_{i,o} and its three components (Eq. (34)). Boxes are normalised cxcywh."""
    if divergence == "skl":
        cls = symmetric_kl(logits_d, logits_n)
    elif divergence == "js":
        cls = jensen_shannon(logits_d, logits_n)
    else:
        raise ValueError(f"unknown divergence {divergence!r}")
    loc = 1.0 - elementwise_iou(cxcywh_to_xyxy(boxes_d), cxcywh_to_xyxy(boxes_n))
    conf = (objectness(logits_d) - objectness(logits_n)).abs()
    w_c, w_b, w_s = weights
    delta = w_c * cls + w_b * loc + w_s * conf
    return delta, {"class": cls, "localization": loc, "confidence": conf}


def pdc_score(logits_d: Tensor, logits_n: Tensor, boxes_d: Tensor, boxes_n: Tensor,
              cfg: PdcConfig | None = None, forced_unavailable_d: Optional[Tensor] = None,
              forced_unavailable_n: Optional[Tensor] = None) -> PDCResult:
    """PDC, its two factors and its components for a set of matched paired objects.

    Args:
        logits_d, logits_n: (N, C) logits of the matched query in the day / night view.
        boxes_d, boxes_n: (N, 4) matched predicted boxes, normalised cxcywh.
        forced_unavailable_*: optional bool (N,), objects with no matched query in that view
            (box-overlap matching, Appendix C.5); they are unavailable regardless of the logits.
    """
    cfg = cfg or PdcConfig()
    n = int(logits_d.shape[0])
    if n == 0:
        raise ValueError("PDC is undefined on an empty set of paired objects")
    logits_d, logits_n = logits_d.detach().double(), logits_n.detach().double()
    boxes_d, boxes_n = boxes_d.detach().double(), boxes_n.detach().double()

    avail_d = objectness(logits_d) >= cfg.tau_obj
    avail_n = objectness(logits_n) >= cfg.tau_obj
    if forced_unavailable_d is not None:
        avail_d = avail_d & ~forced_unavailable_d.bool().to(avail_d.device)
    if forced_unavailable_n is not None:
        avail_n = avail_n & ~forced_unavailable_n.bool().to(avail_n.device)
    joint = avail_d & avail_n

    delta, comps = paired_discrepancy(logits_d, logits_n, boxes_d, boxes_n, cfg.weights, cfg.divergence)
    clipped = delta if cfg.clip is None else delta.clamp(max=cfg.clip)
    per_object = torch.where(joint, clipped, torch.ones_like(clipped))  # failing object contributes exactly 1
    pdc = 1.0 - float(per_object.mean())

    a_joint = float(joint.double().mean())
    if bool(joint.any()):
        stability = 1.0 - float(clipped[joint].mean())
        means = {k: float(c[joint].mean()) for k, c in comps.items()}
        p90 = {k: float(torch.quantile(c[joint], 0.9)) for k, c in comps.items()}
        clip_active = float((delta[joint] > cfg.clip).double().mean()) if cfg.clip is not None else 0.0
    else:
        stability, clip_active = float("nan"), 0.0
        means = {k: float("nan") for k in comps}
        p90 = dict(means)
    return PDCResult(
        pdc=pdc, num_objects=n, availability_day=float(avail_d.double().mean()),
        availability_night=float(avail_n.double().mean()), availability_joint=a_joint, rho_fail=1.0 - a_joint,
        stability=stability, mean_clipped_discrepancy=1.0 - pdc, component_means=means, component_p90=p90,
        clip_active_fraction=clip_active, per_object=per_object, available_joint=joint, delta_unclipped=delta,
    )


def symmetric_factor_decomposition(availability_a: float, stability_a: float, availability_b: float,
                                   stability_b: float) -> dict[str, float]:
    """Symmetric split of PDC_b - PDC_a into a stability part and an availability part (Sec. 5.1).

    Each factor's change is weighted by the mean of the other factor; the two parts sum to the
    difference of the products with no residual.
    """
    stab = (stability_b - stability_a) * 0.5 * (availability_a + availability_b)
    avail = (availability_b - availability_a) * 0.5 * (stability_a + stability_b)
    return {"stability_part": stab, "availability_part": avail,
            "total": availability_b * stability_b - availability_a * stability_a}


# ------------------------------------------------------------------------- appendix diagnostics
def matched_box_switch_rate(boxes_d: Tensor, boxes_n: Tensor, min_iou: float = 0.5) -> float:
    """Share of paired objects whose two matched boxes overlap each other at IoU < ``min_iou`` (Appendix C.5)."""
    iou = elementwise_iou(cxcywh_to_xyxy(boxes_d.double()), cxcywh_to_xyxy(boxes_n.double()))
    return float((iou < min_iou).double().mean())


def gt_overlap_mask(boxes_d: Tensor, boxes_n: Tensor, gt_boxes_d: Tensor, gt_boxes_n: Tensor,
                    min_iou: float = 0.5) -> Tensor:
    """Objects whose matched boxes overlap the ground truth at IoU >= ``min_iou`` in both views (Appendix C.5)."""
    iou_d = elementwise_iou(cxcywh_to_xyxy(boxes_d.double()), cxcywh_to_xyxy(gt_boxes_d.double()))
    iou_n = elementwise_iou(cxcywh_to_xyxy(boxes_n.double()), cxcywh_to_xyxy(gt_boxes_n.double()))
    return (iou_d >= min_iou) & (iou_n >= min_iou)


# ----------------------------------------------------------------------------- evaluation loops
@dataclass
class PairedPredictions:
    logits_d: Tensor
    logits_n: Tensor
    boxes_d: Tensor
    boxes_n: Tensor
    labels: Tensor
    gt_boxes_d: Tensor
    gt_boxes_n: Tensor
    scales: Tensor
    unavailable_d: Tensor
    unavailable_n: Tensor

    def score(self, cfg: PdcConfig | None = None, mask: Optional[Tensor] = None) -> PDCResult:
        m = slice(None) if mask is None else mask
        return pdc_score(self.logits_d[m], self.logits_n[m], self.boxes_d[m], self.boxes_n[m], cfg,
                         self.unavailable_d[m], self.unavailable_n[m])


def _read_view(adapter, images: Tensor, targets: list[dict], cfg: PdcConfig):
    """Matched logits / boxes of every ground-truth object of one view, plus the "no query" mask."""
    out = adapter.forward_stream(images, targets, compute_loss=False)
    matched = gather_matched(out, targets, tuple(images.shape[-2:]))
    unavailable = torch.zeros(matched.num, dtype=torch.bool, device=matched.logits.device)
    if cfg.matching == "hungarian":
        return matched, matched.logits, matched.boxes, unavailable
    if cfg.matching != "box_overlap":
        raise ValueError(f"unknown matching {cfg.matching!r}")
    logits, boxes, unavail = [], [], []
    for b, target in enumerate(targets):
        if int(target["labels"].numel()) == 0:
            continue
        q = match_by_box_overlap(out.logits[b], out.boxes[b], target["boxes"].to(out.boxes.device),
                                 cfg.tau_obj, cfg.box_overlap_min_iou)
        missing = q < 0
        q = q.clamp(min=0)
        logits.append(out.logits[b, q])
        boxes.append(out.boxes[b, q])
        unavail.append(missing)
    if not logits:   # a batch without any annotated object
        return (matched, out.logits.new_zeros(0, out.logits.shape[-1]), out.boxes.new_zeros(0, 4),
                torch.zeros(0, dtype=torch.bool, device=out.logits.device))
    return matched, torch.cat(logits), torch.cat(boxes), torch.cat(unavail)


@torch.no_grad()
def collect_paired_predictions(adapter, pair_batches: Iterable[PairBatch], cfg: PdcConfig | None = None,
                               ) -> PairedPredictions:
    """Run the detector on held-out pairs and read the matched responses of every paired object.

    Two data protocols share this loop:

    * aligned pairs (P-i, P-ii, P-iii, Sec. 5.2): the two views share one annotation list
      (``PairBatch.night_targets is None``);
    * repeated objects (P-iv): each view has its own image and its own boxes, and row k of
      ``targets[i]`` and ``night_targets[i]`` is the same verified participant.
    """
    cfg = cfg or PdcConfig()
    was_training = adapter.training
    adapter.eval()
    cols: dict[str, list[Tensor]] = {k: [] for k in (
        "logits_d", "logits_n", "boxes_d", "boxes_n", "labels", "gt_d", "gt_n", "scales", "un_d", "un_n")}
    for pb in pair_batches:
        night_targets = pb.night_targets if pb.night_targets is not None else pb.targets
        m_d, logits_d, boxes_d, un_d = _read_view(adapter, pb.day_images, pb.targets, cfg)
        m_n, logits_n, boxes_n, un_n = _read_view(adapter, pb.night_images, night_targets, cfg)
        if m_d.num != m_n.num:
            raise ValueError("day and night views must list the same objects in the same order")
        for key, value in (("logits_d", logits_d), ("logits_n", logits_n), ("boxes_d", boxes_d),
                           ("boxes_n", boxes_n), ("labels", m_d.labels), ("gt_d", m_d.gt_boxes),
                           ("gt_n", m_n.gt_boxes), ("scales", m_d.scales), ("un_d", un_d), ("un_n", un_n)):
            cols[key].append(value.detach().cpu())
    adapter.train(was_training)
    cat = {k: torch.cat(v) for k, v in cols.items()}
    return PairedPredictions(cat["logits_d"], cat["logits_n"], cat["boxes_d"], cat["boxes_n"], cat["labels"],
                             cat["gt_d"], cat["gt_n"], cat["scales"], cat["un_d"], cat["un_n"])


def evaluate_pdc(adapter, pair_batches: Iterable[PairBatch], cfg: PdcConfig | None = None) -> PDCResult:
    """PDC of a detector on a held-out pair set."""
    return collect_paired_predictions(adapter, pair_batches, cfg).score(cfg)


def find_repeated_object_candidates(day_boxes: Tensor, day_labels: Tensor, night_boxes: Tensor,
                                    night_labels: Tensor, hours_apart: float, min_iou: float = 0.8,
                                    max_hours: float = 24.0) -> list[tuple[int, int]]:
    """Automatic candidate search of protocol P-iv (Sec. 5.2).

    Candidates are annotated objects of the same class whose boxes overlap with IoU above 0.8 in a
    daytime and a nighttime frame of the same camera captured within 24 hours. Returns (day index,
    night index) pairs, each object used at most once (greedy by IoU). The paper then keeps a
    candidate only after two independent manual inspections, which no code replaces.
    """
    if hours_apart > max_hours or day_boxes.shape[0] == 0 or night_boxes.shape[0] == 0:
        return []
    iou = pairwise_iou(cxcywh_to_xyxy(day_boxes.double()), cxcywh_to_xyxy(night_boxes.double()))
    iou = iou.masked_fill(day_labels[:, None] != night_labels[None, :], 0.0)
    pairs: list[tuple[int, int]] = []
    while True:
        value, flat = iou.flatten().max(dim=0)
        if float(value) <= min_iou:
            break
        i, j = divmod(int(flat), iou.shape[1])
        pairs.append((i, j))
        iou[i, :] = 0.0
        iou[:, j] = 0.0
    return pairs


# ---------------------------------------------------------------------- decision-level stability
def _decide(det_boxes: Tensor, det_labels: Tensor, gt_boxes: Tensor, gt_labels: Tensor, min_iou: float):
    n, device = gt_boxes.shape[0], gt_boxes.device
    if det_boxes.shape[0] == 0:
        return (torch.zeros(n, dtype=torch.bool, device=device), torch.full((n,), -1, dtype=torch.long, device=device),
                torch.zeros(n, dtype=torch.bool, device=device))
    det_boxes, det_labels = det_boxes.to(device), det_labels.to(device)
    iou = pairwise_iou(cxcywh_to_xyxy(gt_boxes.double()), cxcywh_to_xyxy(det_boxes.double()))
    best_iou, best = iou.max(dim=1)
    detected = best_iou >= min_iou
    assigned = torch.where(detected, det_labels[best], torch.full_like(best, -1))
    return detected, assigned, detected & (assigned == gt_labels)


def decision_flip_rates(day_dets: Sequence[dict], night_dets: Sequence[dict], targets: Sequence[dict],
                        night_targets: Optional[Sequence[dict]] = None, min_iou: float = 0.5) -> dict[str, float]:
    """Decision-level stability check of Sec. 6.9.2, a quantity the training loss does not contain.

    ``day_dets`` / ``night_dets``: per pair, the detections kept at the operating threshold (the paper
    uses the threshold that maximises validation F1), as dicts with ``boxes`` (m, 4) and ``labels`` (m,).
    An object is *detected* in a view if a detection of any class overlaps it at IoU >= 0.5; the
    detection of highest overlap is assigned to it and the object is *decided* if that detection has
    the correct class.

    * decision flip rate: fraction of paired objects decided in exactly one view;
    * class flip rate: fraction of objects detected in both views whose assigned detections carry
      different classes.
    """
    night_targets = night_targets if night_targets is not None else targets
    if not (len(day_dets) == len(night_dets) == len(targets) == len(night_targets)):
        raise ValueError("day detections, night detections and targets must have one entry per pair")
    decided_d, decided_n, both, differ = [], [], [], []
    for dd, dn, td, tn in zip(day_dets, night_dets, targets, night_targets):
        det_d, cls_d, dec_d = _decide(dd["boxes"], dd["labels"], td["boxes"], td["labels"], min_iou)
        det_n, cls_n, dec_n = _decide(dn["boxes"], dn["labels"], tn["boxes"], tn["labels"], min_iou)
        decided_d.append(dec_d)
        decided_n.append(dec_n)
        both.append(det_d & det_n)
        differ.append(cls_d != cls_n)
    decided_d, decided_n = torch.cat(decided_d), torch.cat(decided_n)
    both, differ = torch.cat(both), torch.cat(differ)
    n_both = int(both.sum())
    return {
        "decision_flip_rate": float((decided_d ^ decided_n).double().mean()),
        "class_flip_rate": float((differ & both).sum()) / n_both if n_both > 0 else float("nan"),
        "num_objects": int(decided_d.numel()),
        "num_detected_both": n_both,
    }
