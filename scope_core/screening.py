"""Image-level pair screening (curation), paper Sec. 6.1.1.

A generated candidate pair survives only if

1. every annotated object stays in place: each daytime ground-truth box is compared with the box
   predicted on the generated night image by the Day+Night detector, "matched to the annotation by
   class and highest overlap"; an object passes at IoU > 0.85 and an image passes only if all of its
   objects do; and
2. the frame is convincingly nocturnal: the zero-shot CLIP probability of the prompt
   "a traffic surveillance photo at night" against "a traffic surveillance photo in the daytime"
   exceeds 0.7.

The survivors are ranked by night-likelihood and the top 200 form the training pool; the budget
subsets of the sweep are nested prefixes of that ranking (Sec. 6.7). Both tests are automatic.
Graded, per-object admission then continues inside training through the validity weight
(``scope_core.validity``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .box_ops import cxcywh_to_xyxy, pairwise_iou
from .config import ScreeningConfig


@dataclass
class BoxPreservation:
    object_iou: Tensor   # (n,) best same-class IoU of each annotated object (0 if no same-class detection)
    object_pass: Tensor  # (n,) bool
    image_pass: bool


def box_preservation_test(gt_boxes: Tensor, gt_labels: Tensor, det_boxes: Tensor, det_labels: Tensor,
                          iou_threshold: float = 0.85) -> BoxPreservation:
    """Box-preservation test of one generated night image (Sec. 6.1.1).

    Args:
        gt_boxes, gt_labels: daytime annotations, (n, 4) normalised cxcywh and (n,).
        det_boxes, det_labels: detections of the Day+Night detector on the generated night image,
            (m, 4) normalised cxcywh and (m,) assigned classes.
    """
    n = gt_boxes.shape[0]
    if n == 0:
        empty = torch.zeros(0)
        return BoxPreservation(empty, empty.bool(), True)
    if det_boxes.shape[0] == 0:
        iou_best = torch.zeros(n)
    else:
        iou = pairwise_iou(cxcywh_to_xyxy(gt_boxes.float()), cxcywh_to_xyxy(det_boxes.float()))
        same_class = gt_labels[:, None] == det_labels[None, :]
        iou_best = iou.masked_fill(~same_class, 0.0).amax(dim=1)
    object_pass = iou_best > iou_threshold
    return BoxPreservation(iou_best, object_pass, bool(object_pass.all()))


def night_likelihood(image_embedding: Tensor, night_text_embedding: Tensor, day_text_embedding: Tensor,
                     logit_scale: float = 100.0) -> Tensor:
    """Zero-shot CLIP probability of the night prompt against the day prompt (Sec. 6.1.1).

    ``image_embedding`` is (..., F); the text embeddings are (F,). Embeddings are l2-normalised here,
    and the two-way softmax uses CLIP's logit scale.
    """
    img = F.normalize(image_embedding.float(), dim=-1)
    text = F.normalize(torch.stack((night_text_embedding, day_text_embedding)).float(), dim=-1)
    logits = logit_scale * img @ text.t()
    return logits.softmax(dim=-1)[..., 0]


@dataclass
class CandidatePair:
    pair_id: str
    night_likelihood: float
    boxes_preserved: bool
    object_iou: Optional[Tensor] = None
    meta: dict = field(default_factory=dict)


def screen_candidates(candidates: Sequence[CandidatePair], cfg: ScreeningConfig | None = None) -> list[CandidatePair]:
    """Keep the candidates that pass both tests (521 -> 223 in the paper)."""
    cfg = cfg or ScreeningConfig()
    return [c for c in candidates if c.boxes_preserved and c.night_likelihood > cfg.night_likelihood_threshold]


def select_training_pool(passed: Sequence[CandidatePair], top_k: int = 200) -> list[CandidatePair]:
    """Top ``top_k`` survivors by night-likelihood, in ranked order (223 -> 200 in the paper)."""
    ranked = sorted(passed, key=lambda c: c.night_likelihood, reverse=True)
    return ranked[:top_k]


def nested_budget_subset(pool: Sequence[CandidatePair], n_pairs: int,
                         order: Optional[Sequence[int]] = None) -> list[CandidatePair]:
    """Budget subset of the sweep N_p in {0, 20, 50, 100, 150, 200} (Secs. 6.1.3 and 6.7).

    By default the subsets are nested prefixes of the night-likelihood ranking; ``order`` supplies a
    random nested ordering instead (Appendix Table C.2).
    """
    if n_pairs > len(pool):
        raise ValueError("budget exceeds the pool size")
    if order is None:
        return list(pool[:n_pairs])
    return [pool[i] for i in list(order)[:n_pairs]]


def curate(candidates: Sequence[CandidatePair], cfg: ScreeningConfig | None = None) -> dict:
    """Full curation: both tests, then the top-k pool; returns the pool and the stage counts."""
    cfg = cfg or ScreeningConfig()
    passed = screen_candidates(candidates, cfg)
    pool = select_training_pool(passed, cfg.top_k)
    return {"pool": pool, "num_candidates": len(candidates), "num_passed": len(passed), "num_pool": len(pool)}


def build_candidate(pair_id: str, gt_boxes: Tensor, gt_labels: Tensor, det_boxes: Tensor, det_labels: Tensor,
                    night_prob: float, cfg: ScreeningConfig | None = None) -> CandidatePair:
    """Run the box-preservation test and package one candidate."""
    cfg = cfg or ScreeningConfig()
    result = box_preservation_test(gt_boxes, gt_labels, det_boxes, det_labels, cfg.box_iou_threshold)
    return CandidatePair(pair_id=pair_id, night_likelihood=float(night_prob), boxes_preserved=result.image_pass,
                         object_iou=result.object_iou)


def load_clip_night_scorer(device: str = "cpu", model_name: str = "openai/clip-vit-base-patch32",
                           cfg: ScreeningConfig | None = None) -> Callable:
    """Optional: a night-likelihood scorer backed by a public CLIP checkpoint.

    Downloads public weights on first use; never called by the tests. The CLIP variant is an
    implementation detail (not stated in the paper). The returned callable maps a list of PIL images
    to night-likelihoods.
    """
    from transformers import CLIPModel, CLIPProcessor

    cfg = cfg or ScreeningConfig()
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def score(images) -> Tensor:
        inputs = processor(text=[cfg.night_prompt, cfg.day_prompt], images=images, return_tensors="pt", padding=True)
        out = model(**{k: v.to(device) for k, v in inputs.items()})
        return out.logits_per_image.softmax(dim=-1)[:, 0].cpu()

    return score
