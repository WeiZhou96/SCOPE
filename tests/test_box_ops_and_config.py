import math
import pathlib

import torch

from scope_core.box_ops import (coco_scale_bin, cxcywh_to_xyxy, elementwise_giou, elementwise_iou, pairwise_iou,
                                scale_bins_from_normalized_boxes, xyxy_to_cxcywh)
from scope_core.config import ScopeConfig
from scope_core.interface import resolve_scale_bins

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_box_format_round_trip(gen):
    boxes = torch.rand(10, 4, generator=gen)
    assert torch.allclose(xyxy_to_cxcywh(cxcywh_to_xyxy(boxes)), boxes, atol=1e-6)


def test_iou_known_values():
    a = torch.tensor([[0.4, 0.4, 0.6, 0.6]])
    assert elementwise_iou(a, a).item() == 1.0                       # identical boxes: exactly 1
    b = torch.tensor([[0.5, 0.4, 0.7, 0.6]])                        # half overlap along x
    assert math.isclose(elementwise_iou(a, b).item(), 1 / 3, rel_tol=1e-5)
    c = torch.tensor([[0.8, 0.8, 0.9, 0.9]])
    assert elementwise_iou(a, c).item() == 0.0
    assert torch.allclose(pairwise_iou(a, torch.cat([a, b, c])), torch.tensor([[1.0, 1 / 3, 0.0]]), atol=1e-6)


def test_giou_bounds_and_relation_to_iou(gen):
    a = cxcywh_to_xyxy(torch.cat([torch.rand(200, 2, generator=gen), 0.05 + 0.3 * torch.rand(200, 2, generator=gen)], 1))
    b = cxcywh_to_xyxy(torch.cat([torch.rand(200, 2, generator=gen), 0.05 + 0.3 * torch.rand(200, 2, generator=gen)], 1))
    iou, giou = elementwise_iou(a, b), elementwise_giou(a, b)
    assert torch.all(giou <= iou + 1e-6) and torch.all(giou >= -1 - 1e-6) and torch.all(giou <= 1 + 1e-6)
    assert torch.allclose(elementwise_giou(a, a), torch.ones(200), atol=1e-6)
    disjoint = elementwise_giou(torch.tensor([[0.0, 0.0, 0.1, 0.1]]), torch.tensor([[0.8, 0.8, 0.9, 0.9]]))
    assert disjoint.item() < 0


def test_coco_scale_bins():
    # COCO-style scales (paper Sec. 4.5): small < 32^2, medium < 96^2, large otherwise.
    areas = torch.tensor([0.0, 31.0 ** 2, 32.0 ** 2, 95.0 ** 2, 96.0 ** 2, 500.0 ** 2])
    assert coco_scale_bin(areas).tolist() == [0, 0, 1, 1, 2, 2]
    boxes = torch.tensor([[0.5, 0.5, 20 / 1920, 20 / 1080], [0.5, 0.5, 50 / 1920, 50 / 1080], [0.5, 0.5, 0.5, 0.5]])
    assert scale_bins_from_normalized_boxes(boxes, (1080, 1920)).tolist() == [0, 1, 2]


def test_scale_bin_precedence():
    boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    base = {"labels": torch.tensor([0]), "boxes": boxes}
    assert resolve_scale_bins(base, (64, 64)).tolist() == [1]                        # 32x32 px on the input
    assert resolve_scale_bins({**base, "orig_size": (1080, 1920)}, (64, 64)).tolist() == [2]
    assert resolve_scale_bins({**base, "orig_size": (1080, 1920), "area": torch.tensor([100.0])}, (64, 64)).tolist() == [0]
    assert resolve_scale_bins({**base, "area": torch.tensor([100.0]), "scale": torch.tensor([2])}, (64, 64)).tolist() == [2]


def test_default_config_carries_the_paper_values():
    cfg = ScopeConfig()
    # Sec. 6.3: lambda_1, lambda_2, alpha, beta, tau, m, delta, tau_geom, tau_obj, (lambda_b, lambda_g, lambda_s)
    assert (cfg.objective.lambda1, cfg.objective.lambda2) == (0.5, 0.05)
    assert (cfg.scoc.alpha, cfg.cpp.beta, cfg.scoc.tau, cfg.cpp.momentum, cfg.cpp.delta) == (1.0, 0.3, 0.1, 0.99, 0.5)
    assert (cfg.validity.tau_geom, cfg.scoc.tau_obj, cfg.pdc.tau_obj) == (0.7, 0.05, 0.05)
    assert (cfg.scoc.lambda_b, cfg.scoc.lambda_g, cfg.scoc.lambda_s) == (2.0, 0.5, 0.5)
    assert cfg.validity.b == (1.0, 1.0, 1.0, 1.5, 1.5)                               # Sec. 4.4
    assert (cfg.projection.hidden_dim, cfg.projection.out_dim) == (512, 256)         # Sec. 6.3
    assert (cfg.schedule.warmup_epochs, cfg.schedule.joint_epochs, cfg.cpp.t_freeze) == (20, 40, 500)   # Sec. 6.3
    assert cfg.schedule.stream_ratio == (4, 4, 1)
    assert (cfg.schedule.lr, cfg.schedule.lr_backbone, cfg.schedule.weight_decay) == (1e-4, 1e-5, 1e-4)
    assert (cfg.schedule.lr_warmup_iters, cfg.schedule.grad_clip_norm, cfg.schedule.weight_ema_decay) == (2000, 0.1, 0.9999)
    assert cfg.pdc.weights == (1 / 3, 1 / 3, 1 / 3) and cfg.pdc.clip == 1.0          # Sec. 5.1, Eq. (34)
    assert (cfg.screening.box_iou_threshold, cfg.screening.night_likelihood_threshold, cfg.screening.top_k) == (0.85, 0.7, 200)


def test_yaml_config_equals_defaults():
    cfg = ScopeConfig.from_yaml(ROOT / "configs" / "scope_rtdetr_r50.yaml")
    assert cfg.to_dict() == ScopeConfig().to_dict()


def test_config_rejects_unknown_keys():
    try:
        ScopeConfig.from_dict({"scoc": {"not_a_key": 1}})
    except KeyError:
        return
    raise AssertionError("unknown key was accepted")
