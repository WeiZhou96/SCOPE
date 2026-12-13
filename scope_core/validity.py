"""Pair validity as an admissibility proxy, paper Sec. 4.4.

    v_{i,o} = q_fid_{i,o} * q_obs_{i,o}  in [0, 1]                               (Eq. (22))
    q_fid = 1/2 [1 + cos(f_ssl(crop_d), f_ssl(crop_n))] * 1[IoU(b_d, b_n) > tau_geom]   (Eq. (23))
    q_obs = sigmoid(b1 C_loc + b2 G_loc + b3 S_det^n - b4 R_under - b5 R_over)   (Eq. (24))

"All cues are computed once with a fixed warm-up detector and detached from the SCOC gradients"
(Sec. 4.4): everything here runs under ``torch.no_grad`` and returns plain tensors.

The self-supervised encoder f_ssl (DINOv2 ViT-B/14 in the paper) is injected as a callable so that
no weights are needed to import or test this module; ``load_dinov2_vitb14_encoder`` builds the real one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .box_ops import cxcywh_to_xyxy, elementwise_iou
from .config import ValidityConfig

CUE_NAMES = ("C_loc", "G_loc", "S_det_n", "R_under", "R_over")


# ------------------------------------------------------------------------------------- crops
def roi_align_crops(image: Tensor, boxes_cxcywh: Tensor, size: int = 224) -> Tensor:
    """RoI-aligned ``size x size`` crops (Sec. 4.4) of one image.

    Args:
        image: (3, H, W) tensor with values in [0, 1].
        boxes_cxcywh: (n, 4) normalised boxes of the annotated objects.
    Returns:
        (n, 3, size, size) crops.
    """
    from torchvision.ops import roi_align

    if boxes_cxcywh.shape[0] == 0:
        return image.new_zeros(0, image.shape[0], size, size)
    h, w = image.shape[-2:]
    scale = torch.tensor([w, h, w, h], dtype=torch.float32, device=image.device)
    boxes_px = cxcywh_to_xyxy(boxes_cxcywh.float()) * scale
    return roi_align(image[None].float(), [boxes_px], output_size=(size, size), spatial_scale=1.0,
                     sampling_ratio=2, aligned=True)


def luminance(crops: Tensor) -> Tensor:
    """Rec. 601 luma of (n, 3, h, w) RGB crops in [0, 1] -> (n, h, w)."""
    r, g, b = crops[:, 0], crops[:, 1], crops[:, 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


# -------------------------------------------------------------------------- observability cues
def local_contrast(luma: Tensor, eps: float = 1e-6) -> Tensor:
    """C_loc: Michelson contrast (I_max - I_min) / (I_max + I_min) of the object crop."""
    flat = luma.flatten(1)
    hi, lo = flat.amax(dim=1), flat.amin(dim=1)
    return (hi - lo) / (hi + lo + eps)


def gradient_magnitude(luma: Tensor) -> Tensor:
    """G_loc: mean Sobel gradient magnitude of the object crop."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=luma.device, dtype=luma.dtype)
    ky = kx.t()
    x = luma[:, None]
    gx = F.conv2d(x, kx[None, None])
    gy = F.conv2d(x, ky[None, None])
    return torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-12).flatten(1).mean(dim=1)


def exposure_ratios(luma: Tensor, under: float = 0.10, over: float = 0.90) -> tuple[Tensor, Tensor]:
    """R_under, R_over: fraction of crop pixels darker than ``under`` / brighter than ``over``."""
    flat = luma.flatten(1)
    return (flat < under).float().mean(dim=1), (flat > over).float().mean(dim=1)


def raw_observability_cues(night_image: Tensor, gt_boxes: Tensor, det_conf_night: Tensor,
                           cfg: ValidityConfig | None = None) -> Tensor:
    """Un-normalised cues (n, 5) in the order ``CUE_NAMES`` for the objects of one night image.

    ``det_conf_night`` is S_det^n, the warm-up detector's confidence max_c sigmoid(a_c) of the query
    matched to each object in the night view.
    """
    cfg = cfg or ValidityConfig()
    crops = roi_align_crops(night_image, gt_boxes, cfg.crop_size)
    luma = luminance(crops).clamp(0, 1)
    r_under, r_over = exposure_ratios(luma, cfg.under_exposure_threshold, cfg.over_exposure_threshold)
    return torch.stack(
        (local_contrast(luma), gradient_magnitude(luma), det_conf_night.float().to(luma.device), r_under, r_over),
        dim=1,
    )


class ObservabilityCalibrator:
    """Min-max normalisation of the observability cues on a held-out calibration subset (Sec. 4.4).

    The paper uses "about 200 day/night images from the 37 training cameras". ``fit`` takes the raw
    cues of all annotated objects of that subset; ``transform`` maps each cue to [0, 1] with the
    fitted range and clips values that fall outside it.
    """

    def __init__(self, normalize: tuple = (True, True, True, True, True)) -> None:
        self.normalize = tuple(bool(x) for x in normalize)
        self.min: Optional[Tensor] = None
        self.max: Optional[Tensor] = None

    def fit(self, raw_cues: Tensor) -> "ObservabilityCalibrator":
        if raw_cues.ndim != 2 or raw_cues.shape[1] != len(CUE_NAMES) or raw_cues.shape[0] == 0:
            raise ValueError("raw_cues must be (M, 5) with M > 0")
        self.min = raw_cues.amin(dim=0).float()
        self.max = raw_cues.amax(dim=0).float()
        return self

    def transform(self, raw_cues: Tensor) -> Tensor:
        if self.min is None or self.max is None:
            raise RuntimeError("calibrator is not fitted")
        lo, hi = self.min.to(raw_cues.device), self.max.to(raw_cues.device)
        normed = ((raw_cues - lo) / (hi - lo).clamp(min=1e-12)).clamp(0.0, 1.0)
        keep = torch.tensor(self.normalize, device=raw_cues.device)
        return torch.where(keep[None, :], normed, raw_cues.float())

    def state_dict(self) -> dict:
        return {"min": self.min, "max": self.max, "normalize": self.normalize}

    def load_state_dict(self, state: dict) -> None:
        self.min, self.max, self.normalize = state["min"], state["max"], tuple(state["normalize"])


def night_observability(cues: Tensor, b: tuple = (1.0, 1.0, 1.0, 1.5, 1.5)) -> Tensor:
    """q_obs = sigmoid(b1 C_loc + b2 G_loc + b3 S_det^n - b4 R_under - b5 R_over), Eq. (24).

    ``cues`` is (n, 5) in the order ``CUE_NAMES`` (already normalised).
    """
    signs = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0], device=cues.device, dtype=cues.dtype)
    weights = torch.tensor(b, device=cues.device, dtype=cues.dtype) * signs
    return torch.sigmoid((cues * weights).sum(dim=1))


# ------------------------------------------------------------------------------ content fidelity
def content_fidelity(feat_d: Tensor, feat_n: Tensor, pred_boxes_d: Tensor, pred_boxes_n: Tensor,
                     tau_geom: float = 0.7) -> tuple[Tensor, Tensor, Tensor]:
    """q_fid (Eq. (23)).

    Args:
        feat_d, feat_n: (n, F) self-supervised embeddings of the day / night crops.
        pred_boxes_d, pred_boxes_n: (n, 4) warm-up-detector boxes matched to the object in each view
            (normalised cxcywh); the gate is the strict inequality IoU > tau_geom.
    Returns:
        q_fid (n,), the cosine similarity (n,), and the cross-view IoU (n,).
    """
    cos = F.cosine_similarity(feat_d.float(), feat_n.float(), dim=-1)
    iou = elementwise_iou(cxcywh_to_xyxy(pred_boxes_d.float()), cxcywh_to_xyxy(pred_boxes_n.float()))
    q_fid = 0.5 * (1.0 + cos) * (iou > tau_geom).to(cos.dtype)
    return q_fid.clamp(0.0, 1.0), cos, iou


def combine_validity(q_fid: Tensor, q_obs: Tensor, gate: str = "product",
                     hard_threshold: float | None = None) -> Tensor:
    """v = q_fid * q_obs (Eq. (22)) and the gate variants of Table 11 (Block A)."""
    if gate == "product":
        v = q_fid * q_obs
    elif gate == "fid":
        v = q_fid.clone()
    elif gate == "obs":
        v = q_obs.clone()
    elif gate == "none":
        v = torch.ones_like(q_fid)
    else:
        raise ValueError(f"unknown gate {gate!r}")
    if hard_threshold is not None:  # hard v >= threshold filter (Sec. 6.9.3)
        v = (v >= hard_threshold).to(v.dtype)
    return v.clamp(0.0, 1.0).detach()


@dataclass
class ValidityOutput:
    v: Tensor
    q_fid: Tensor
    q_obs: Tensor
    cosine: Tensor
    geom_iou: Tensor
    cues_raw: Tensor
    cues_norm: Tensor


class ValidityEstimator:
    """Computes v_{i,o} for the paired objects of one day/night image pair (Algorithm 1, Stage 2)."""

    def __init__(self, ssl_encoder: Callable[[Tensor], Tensor], calibrator: ObservabilityCalibrator,
                 cfg: ValidityConfig | None = None) -> None:
        self.ssl_encoder = ssl_encoder
        self.calibrator = calibrator
        self.cfg = cfg or ValidityConfig()

    @torch.no_grad()
    def __call__(self, day_image: Tensor, night_image: Tensor, gt_boxes: Tensor, pred_boxes_d: Tensor,
                 pred_boxes_n: Tensor, det_conf_night: Tensor) -> ValidityOutput:
        cfg = self.cfg
        gt_boxes = gt_boxes.to(day_image.device)
        crops_d = roi_align_crops(day_image, gt_boxes, cfg.crop_size)
        crops_n = roi_align_crops(night_image, gt_boxes, cfg.crop_size)
        feat_d, feat_n = self.ssl_encoder(crops_d), self.ssl_encoder(crops_n)
        q_fid, cos, iou = content_fidelity(feat_d, feat_n, pred_boxes_d, pred_boxes_n, cfg.tau_geom)
        cues_raw = raw_observability_cues(night_image, gt_boxes, det_conf_night, cfg)
        cues_norm = self.calibrator.transform(cues_raw)
        q_obs = night_observability(cues_norm, cfg.b)
        v = combine_validity(q_fid, q_obs, cfg.gate, cfg.hard_threshold)
        return ValidityOutput(v=v, q_fid=q_fid, q_obs=q_obs, cosine=cos, geom_iou=iou,
                              cues_raw=cues_raw, cues_norm=cues_norm)


def validity_mass_stats(v: Tensor) -> dict[str, float]:
    """Total validity mass, mean validity and effective number (sum v)^2 / sum v^2 (Sec. 6.9.3, Table C.7)."""
    v = v.double()
    total, sq = float(v.sum()), float(v.pow(2).sum())
    return {
        "num_objects": int(v.numel()),
        "validity_mass": total,
        "mean_validity": total / max(int(v.numel()), 1),
        "effective_number": (total * total / sq) if sq > 0 else 0.0,
        "fraction_above_0.7": float((v > 0.7).double().mean()) if v.numel() else 0.0,
    }


def load_dinov2_vitb14_encoder(device: str = "cpu", model_name: str = "facebook/dinov2-base") -> Callable[[Tensor], Tensor]:
    """Optional: the paper's f_ssl, DINOv2 ViT-B/14 (Sec. 4.4), through HuggingFace transformers.

    Downloads public weights on first use; it is never called by the tests. The CLS token of the
    last layer is used as the crop embedding (the choice of token is an implementation detail, not stated in the paper).
    """
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_name).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(crops: Tensor) -> Tensor:
        if crops.shape[0] == 0:
            return crops.new_zeros(0, model.config.hidden_size)
        x = (crops.to(device).float() - mean) / std
        return model(pixel_values=x).last_hidden_state[:, 0]

    return encode
