"""Box utilities shared by SCOC, validity, CPP and PDC.

Boxes predicted by DETR-family detectors are normalised ``(cx, cy, w, h)`` in [0, 1].
IoU / GIoU are computed after conversion to ``(x1, y1, x2, y2)``.
"""
from __future__ import annotations

import torch
from torch import Tensor

# COCO-style object scales (paper Sec. 4.5: S = {small, medium, large}).
COCO_SMALL_MAX_AREA = 32.0 ** 2
COCO_MEDIUM_MAX_AREA = 96.0 ** 2
SCALE_NAMES = ("small", "medium", "large")


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)


def xyxy_to_cxcywh(boxes: Tensor) -> Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack((0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1), dim=-1)


def box_area(boxes_xyxy: Tensor) -> Tensor:
    w = (boxes_xyxy[..., 2] - boxes_xyxy[..., 0]).clamp(min=0)
    h = (boxes_xyxy[..., 3] - boxes_xyxy[..., 1]).clamp(min=0)
    return w * h


def _inter_union(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a) + box_area(b) - inter
    return inter, union


def elementwise_iou(a_xyxy: Tensor, b_xyxy: Tensor, eps: float = 1e-12) -> Tensor:
    """IoU of row-aligned boxes, shape (N,). Identical non-degenerate boxes give exactly 1."""
    inter, union = _inter_union(a_xyxy, b_xyxy)
    return inter / union.clamp(min=eps)


def elementwise_giou(a_xyxy: Tensor, b_xyxy: Tensor, eps: float = 1e-12) -> Tensor:
    """Generalised IoU of row-aligned boxes, shape (N,), in [-1, 1]."""
    inter, union = _inter_union(a_xyxy, b_xyxy)
    iou = inter / union.clamp(min=eps)
    lt = torch.minimum(a_xyxy[..., :2], b_xyxy[..., :2])
    rb = torch.maximum(a_xyxy[..., 2:], b_xyxy[..., 2:])
    wh = (rb - lt).clamp(min=0)
    enclose = wh[..., 0] * wh[..., 1]
    return iou - (enclose - union) / enclose.clamp(min=eps)


def pairwise_iou(a_xyxy: Tensor, b_xyxy: Tensor, eps: float = 1e-12) -> Tensor:
    """IoU matrix (N, M)."""
    return elementwise_iou(a_xyxy[:, None, :], b_xyxy[None, :, :], eps)


def pairwise_giou(a_xyxy: Tensor, b_xyxy: Tensor, eps: float = 1e-12) -> Tensor:
    """GIoU matrix (N, M)."""
    return elementwise_giou(a_xyxy[:, None, :], b_xyxy[None, :, :], eps)


def coco_scale_bin(area_px: Tensor) -> Tensor:
    """COCO-style scale index from a pixel area: 0 small (<32^2), 1 medium (<96^2), 2 large."""
    area_px = torch.as_tensor(area_px)
    bins = torch.full(area_px.shape, 2, dtype=torch.long, device=area_px.device)
    bins[area_px < COCO_MEDIUM_MAX_AREA] = 1
    bins[area_px < COCO_SMALL_MAX_AREA] = 0
    return bins


def scale_bins_from_normalized_boxes(boxes_cxcywh: Tensor, image_hw: tuple[float, float]) -> Tensor:
    """Scale bins of normalised cxcywh boxes for an image of pixel size ``image_hw = (H, W)``."""
    h, w = float(image_hw[0]), float(image_hw[1])
    area = (boxes_cxcywh[..., 2] * w) * (boxes_cxcywh[..., 3] * h)
    return coco_scale_bin(area)
