"""Hungarian matching between ground-truth objects and detector queries.

The paper reads every object-conditioned response "from the detector query matched to object o" by
Hungarian matching (Secs. 4.2 and 4.3.1) and evaluates PDC with "the same Hungarian matching as
training" (Sec. 5.1). The cost below is the public RT-DETR matcher (focal class cost 2, L1 box cost 5,
GIoU cost 2), implemented here so that the fake detector and the PDC evaluation do not depend on any detector
library. A real RT-DETR adapter should pass its own matcher result instead (see adapters/hf_rtdetr.py).
"""
from __future__ import annotations

import torch
from torch import Tensor

from .box_ops import cxcywh_to_xyxy, pairwise_giou, pairwise_iou

Match = tuple[Tensor, Tensor]  # (query indices, ground-truth indices), both LongTensor (n,)


class HungarianMatcher:
    def __init__(self, class_cost: float = 2.0, bbox_cost: float = 5.0, giou_cost: float = 2.0,
                 alpha: float = 0.25, gamma: float = 2.0) -> None:
        self.class_cost, self.bbox_cost, self.giou_cost = class_cost, bbox_cost, giou_cost
        self.alpha, self.gamma = alpha, gamma

    @torch.no_grad()
    def cost_matrix(self, logits: Tensor, boxes: Tensor, gt_labels: Tensor, gt_boxes: Tensor) -> Tensor:
        """Cost (Q, n) for one image. ``logits`` (Q, C), ``boxes``/``gt_boxes`` normalised cxcywh."""
        prob = logits.sigmoid()[:, gt_labels]
        neg = (1 - self.alpha) * prob.pow(self.gamma) * (-(1 - prob + 1e-8).log())
        pos = self.alpha * (1 - prob).pow(self.gamma) * (-(prob + 1e-8).log())
        cost_class = pos - neg
        cost_bbox = torch.cdist(boxes, gt_boxes, p=1)
        cost_giou = -pairwise_giou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(gt_boxes))
        return self.bbox_cost * cost_bbox + self.class_cost * cost_class + self.giou_cost * cost_giou

    @torch.no_grad()
    def __call__(self, logits: Tensor, boxes: Tensor, targets: list[dict]) -> list[Match]:
        """``logits`` (B, Q, C), ``boxes`` (B, Q, 4); returns one (query_idx, gt_idx) pair per image."""
        from scipy.optimize import linear_sum_assignment

        matches: list[Match] = []
        for b, target in enumerate(targets):
            n = int(target["labels"].numel())
            if n == 0:
                empty = torch.zeros(0, dtype=torch.long)
                matches.append((empty, empty.clone()))
                continue
            cost = self.cost_matrix(logits[b].float(), boxes[b].float(), target["labels"], target["boxes"].float())
            q_idx, g_idx = linear_sum_assignment(cost.cpu().numpy())
            matches.append((torch.as_tensor(q_idx, dtype=torch.long), torch.as_tensor(g_idx, dtype=torch.long)))
        return matches


@torch.no_grad()
def match_by_box_overlap(logits: Tensor, boxes: Tensor, gt_boxes: Tensor, tau_obj: float,
                         min_iou: float = 0.5) -> Tensor:
    """PDC matching variant "by box overlap alone" (Appendix C.5).

    Each object is matched to the query of highest box overlap among the queries whose objectness
    ``max_c sigmoid(a_c)`` reaches ``tau_obj``; an object with no such query at IoU >= ``min_iou``
    counts as unavailable.

    Args:
        logits: (Q, C) class logits of one view of one image.
        boxes: (Q, 4) normalised cxcywh predictions.
        gt_boxes: (n, 4) normalised cxcywh ground-truth boxes.
    Returns:
        LongTensor (n,) with the matched query index, or -1 when the object is unavailable.
    """
    n = gt_boxes.shape[0]
    out = torch.full((n,), -1, dtype=torch.long, device=boxes.device)
    if n == 0 or boxes.shape[0] == 0:
        return out
    objectness = logits.sigmoid().amax(dim=-1)
    iou = pairwise_iou(cxcywh_to_xyxy(gt_boxes.float()), cxcywh_to_xyxy(boxes.float()))  # (n, Q)
    iou = iou.masked_fill(~(objectness >= tau_obj)[None, :], -1.0)
    best_iou, best_q = iou.max(dim=1)
    ok = best_iou >= min_iou
    out[ok] = best_q[ok]
    return out
