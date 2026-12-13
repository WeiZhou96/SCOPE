"""RT-DETR post-processing as the paper describes it (Secs. 3.2 and 6.1.3).

No non-maximum suppression: the K = 300 highest query-class sigmoid scores of an image are kept and
no score threshold is applied (COCO evaluation then keeps at most 100 detections per image in score
order). Used here for the numerical check of Proposition 1 and for the decision-level measure.
"""
from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def rtdetr_topk_postprocess(logits: Tensor, boxes: Tensor, top_k: int = 300, ranking: str = "sigmoid",
                            score_threshold: float | None = None) -> dict[str, Tensor]:
    """Top-K selection over the query-class scores of one image.

    Args:
        logits: (Q, C); boxes: (Q, 4).
        ranking: "sigmoid" is the detector's own ranking; "softmax" ranks the same outputs by softmax
            probability (the counter-example of Sec. 3.2 / Appendix C.1, not used for any reported AP).
        score_threshold: optional operating threshold (decision-level measure only).
    Returns:
        ``scores``, ``labels``, ``query`` (index of the source query) and ``boxes``, in score order.
    """
    num_queries, num_classes = logits.shape
    if ranking == "sigmoid":
        scores = logits.sigmoid()
    elif ranking == "softmax":
        scores = logits.softmax(dim=-1)
    else:
        raise ValueError(f"unknown ranking {ranking!r}")
    k = min(top_k, num_queries * num_classes)
    top_scores, index = torch.topk(scores.flatten(), k, sorted=True)
    query = torch.div(index, num_classes, rounding_mode="floor")
    labels = index % num_classes
    out = {"scores": top_scores, "labels": labels, "query": query, "boxes": boxes[query]}
    if score_threshold is not None:
        keep = top_scores >= score_threshold
        out = {name: value[keep] for name, value in out.items()}
    return out
