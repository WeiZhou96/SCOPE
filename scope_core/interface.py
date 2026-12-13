"""The thin interface between SCOPE and a base detector.

SCOPE never touches the detector internals. For each stream batch it needs exactly the tensors that
the paper reads from "the detector query matched to object o" (Eq. (6); Secs. 4.2 and
4.3.1):

* ``logits``          (B, Q, C)   class logits a of the last decoder layer (RT-DETR: C independent
                                  sigmoid scores, no background logit, Sec. 4.3.1);
* ``boxes``           (B, Q, 4)   predicted boxes, normalised (cx, cy, w, h);
* ``query_features``  (B, Q, D_z) object queries "read from the output of the last decoder layer" (Sec. 4.2);
* ``matches``         per image   Hungarian assignment (query indices, ground-truth indices);
* ``det_loss``        scalar      the detector's own detection loss on this stream batch (Eq. (33)).

Targets are a list with one dict per image:
    ``labels``  LongTensor (n,)      class indices in [0, C)
    ``boxes``   FloatTensor (n, 4)   normalised (cx, cy, w, h)
and optionally, for the COCO-style scale bins of CPP (first one present wins):
    ``scale``     LongTensor (n,)   0 small / 1 medium / 2 large, supplied by the dataset
    ``area``      FloatTensor (n,)  pixel area of the original annotation (COCO ``area``)
    ``orig_size`` (H, W)            original image size, combined with the normalised boxes
If none is present the network input size is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from .box_ops import coco_scale_bin, scale_bins_from_normalized_boxes
from .matching import Match


@dataclass
class StreamOutput:
    logits: Tensor
    boxes: Tensor
    query_features: Tensor
    matches: list[Match]
    det_loss: Optional[Tensor] = None
    det_loss_dict: Optional[dict] = None


@runtime_checkable
class DetectorAdapter(Protocol):
    """What a detector must expose to be trained with SCOPE."""

    num_classes: int
    feature_dim: int

    def forward_stream(self, images: Tensor, targets: list[dict], compute_loss: bool = True) -> StreamOutput:
        """Run the detector on one stream batch and return the tensors listed in the module docstring."""
        ...

    def detector_parameters(self) -> Iterable[nn.Parameter]:
        """All parameters of the deployed detector."""
        ...

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        """Backbone parameters (trained with the lower learning rate, Sec. 6.3)."""
        ...


@dataclass
class MatchedObjects:
    """Per-ground-truth-object responses, ordered by (image index, ground-truth index).

    Because the two views of a pair share one target list (y^pd = y^pn = y^p, Sec. 3.1.1), row k of the
    day-view and of the night-view ``MatchedObjects`` refer to the same annotated object (i, o).
    """

    logits: Tensor       # (N, C)
    boxes: Tensor        # (N, 4) predicted, normalised cxcywh
    features: Tensor     # (N, D_z)
    labels: Tensor       # (N,)
    gt_boxes: Tensor     # (N, 4)
    scales: Tensor       # (N,) COCO-style scale bin
    image_index: Tensor  # (N,)
    gt_index: Tensor     # (N,)

    @property
    def num(self) -> int:
        return int(self.labels.numel())

    @staticmethod
    def cat(items: list["MatchedObjects"]) -> "MatchedObjects":
        offset, image_index = 0, []
        for item in items:
            image_index.append(item.image_index + offset)
            offset += int(item.image_index.max().item()) + 1 if item.num > 0 else 0
        return MatchedObjects(
            logits=torch.cat([i.logits for i in items]),
            boxes=torch.cat([i.boxes for i in items]),
            features=torch.cat([i.features for i in items]),
            labels=torch.cat([i.labels for i in items]),
            gt_boxes=torch.cat([i.gt_boxes for i in items]),
            scales=torch.cat([i.scales for i in items]),
            image_index=torch.cat(image_index),
            gt_index=torch.cat([i.gt_index for i in items]),
        )


def resolve_scale_bins(target: dict, input_hw: tuple[int, int]) -> Tensor:
    """COCO-style scale bin of every object of one image (see module docstring for the precedence)."""
    boxes = target["boxes"]
    if "scale" in target:
        return torch.as_tensor(target["scale"], dtype=torch.long, device=boxes.device)
    if "area" in target:
        return coco_scale_bin(torch.as_tensor(target["area"], dtype=torch.float32, device=boxes.device))
    if "orig_size" in target:
        size = target["orig_size"]
        return scale_bins_from_normalized_boxes(boxes, (float(size[0]), float(size[1])))
    return scale_bins_from_normalized_boxes(boxes, input_hw)


def gather_matched(output: StreamOutput, targets: list[dict], input_hw: tuple[int, int]) -> MatchedObjects:
    """Read the matched-query response of every ground-truth object of a stream batch."""
    device = output.logits.device
    logits, boxes, feats, labels, gt_boxes, scales, img_idx, gt_idx = [], [], [], [], [], [], [], []
    for b, (q_idx, g_idx) in enumerate(output.matches):
        target = targets[b]
        n = int(target["labels"].numel())
        if n == 0:
            continue
        if int(g_idx.numel()) != n:
            raise ValueError(
                f"image {b}: {n} ground-truth objects but {int(g_idx.numel())} matched queries; "
                "SCOPE needs one matched query per object (use at least as many queries as objects)."
            )
        order = torch.argsort(g_idx)
        q = q_idx[order].to(device)
        logits.append(output.logits[b, q])
        boxes.append(output.boxes[b, q])
        feats.append(output.query_features[b, q])
        labels.append(target["labels"].to(device))
        gt_boxes.append(target["boxes"].to(device))
        scales.append(resolve_scale_bins(target, input_hw).to(device))
        img_idx.append(torch.full((n,), b, dtype=torch.long, device=device))
        gt_idx.append(torch.arange(n, dtype=torch.long, device=device))
    if not labels:
        c, dz = output.logits.shape[-1], output.query_features.shape[-1]
        zl = torch.zeros(0, dtype=torch.long, device=device)
        return MatchedObjects(
            logits=output.logits.new_zeros(0, c), boxes=output.boxes.new_zeros(0, 4),
            features=output.query_features.new_zeros(0, dz), labels=zl, gt_boxes=output.boxes.new_zeros(0, 4),
            scales=zl.clone(), image_index=zl.clone(), gt_index=zl.clone(),
        )
    return MatchedObjects(
        logits=torch.cat(logits), boxes=torch.cat(boxes), features=torch.cat(feats), labels=torch.cat(labels),
        gt_boxes=torch.cat(gt_boxes), scales=torch.cat(scales), image_index=torch.cat(img_idx),
        gt_index=torch.cat(gt_idx),
    )
