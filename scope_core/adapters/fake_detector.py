"""A tiny DETR-shaped detector for tests.

It is not RT-DETR. It only reproduces the shapes and the contract of the interface: Q object
queries, a (B, Q, D_z) last-layer query feature, C independent sigmoid class logits, normalised
(cx, cy, w, h) boxes, Hungarian matching and a set-prediction detection loss normalised by the
number of boxes of the stream batch.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..box_ops import cxcywh_to_xyxy, elementwise_giou
from ..interface import StreamOutput
from ..matching import HungarianMatcher


class FakeDetector(nn.Module):
    def __init__(self, num_classes: int = 3, num_queries: int = 20, dim: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, dim, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.query_embed = nn.Embedding(num_queries, dim)
        self.cross_attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, num_classes)
        self.box_head = nn.Linear(dim, 4)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        memory = self.backbone(images).flatten(2).transpose(1, 2)            # (B, 16, dim)
        queries = self.query_embed.weight[None].expand(images.shape[0], -1, -1)
        hidden = self.norm1(queries + self.cross_attn(queries, memory, memory, need_weights=False)[0])
        hidden = self.norm2(hidden + self.ffn(hidden))                        # "last decoder layer" output
        return self.class_head(hidden), self.box_head(hidden).sigmoid(), hidden


class FakeDetectorAdapter(nn.Module):
    """``DetectorAdapter`` implementation around ``FakeDetector``."""

    def __init__(self, num_classes: int = 3, num_queries: int = 20, dim: int = 32) -> None:
        super().__init__()
        self.detector = FakeDetector(num_classes, num_queries, dim)
        self.num_classes, self.feature_dim = num_classes, dim
        self.matcher = HungarianMatcher()

    def detector_parameters(self) -> Iterable[nn.Parameter]:
        return self.detector.parameters()

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        return self.detector.backbone.parameters()

    def _detection_loss(self, logits: Tensor, boxes: Tensor, targets: list[dict], matches) -> tuple[Tensor, dict]:
        num_boxes = max(sum(int(t["labels"].numel()) for t in targets), 1)
        target_cls = torch.zeros_like(logits)
        l1 = logits.sum() * 0.0
        giou = logits.sum() * 0.0
        for b, (q_idx, g_idx) in enumerate(matches):
            if q_idx.numel() == 0:
                continue
            q_idx, g_idx = q_idx.to(logits.device), g_idx.to(logits.device)
            target_cls[b, q_idx, targets[b]["labels"][g_idx]] = 1.0
            src, tgt = boxes[b, q_idx], targets[b]["boxes"][g_idx]
            l1 = l1 + (src - tgt).abs().sum()
            giou = giou + (1.0 - elementwise_giou(cxcywh_to_xyxy(src), cxcywh_to_xyxy(tgt))).sum()
        prob = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, target_cls, reduction="none")
        focal = (0.25 * target_cls + 0.75 * (1 - target_cls)) * (target_cls - prob).abs().pow(2) * bce
        parts = {"loss_cls": focal.sum() / num_boxes, "loss_bbox": 5.0 * l1 / num_boxes,
                 "loss_giou": 2.0 * giou / num_boxes}
        return sum(parts.values()), parts

    def forward_stream(self, images: Tensor, targets: list[dict], compute_loss: bool = True) -> StreamOutput:
        logits, boxes, hidden = self.detector(images)
        matches = self.matcher(logits.detach(), boxes.detach(), targets)
        det_loss, det_dict = (self._detection_loss(logits, boxes, targets, matches) if compute_loss else (None, None))
        return StreamOutput(logits=logits, boxes=boxes, query_features=hidden, matches=matches,
                            det_loss=det_loss, det_loss_dict=det_dict)
