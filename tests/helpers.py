"""Synthetic data builders shared by the tests."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from scope_core.config import ScopeConfig
from scope_core.data import PairBatch, ThreeStreamBatch


def random_boxes(n: int, g: torch.Generator) -> torch.Tensor:
    centre = 0.25 + 0.5 * torch.rand(n, 2, generator=g)
    size = 0.01 + 0.2 * torch.rand(n, 2, generator=g)
    return torch.cat([centre, size], dim=1)


def make_targets(num_images: int, g: torch.Generator, num_classes: int = 3, min_obj: int = 2, max_obj: int = 4,
                 orig_size=(1080, 1920)) -> list[dict]:
    targets = []
    for _ in range(num_images):
        n = int(torch.randint(min_obj, max_obj + 1, (1,), generator=g))
        targets.append({
            "labels": torch.randint(0, num_classes, (n,), generator=g),
            "boxes": random_boxes(n, g),
            "orig_size": orig_size,
        })
    return targets


def make_pair_images(n: int, size: int, g: torch.Generator):
    day = torch.rand(n, 3, size, size, generator=g)
    night = (0.35 * day + 0.03 * torch.rand(n, 3, size, size, generator=g)).clamp(0, 1)
    return day, night


def make_batch(g: torch.Generator, size: int = 64, n_day: int = 2, n_night: int = 2, n_pair: int = 1,
               pair_id_offset: int = 0) -> ThreeStreamBatch:
    pair_day, pair_night = make_pair_images(n_pair, size, g)
    return ThreeStreamBatch(
        day_images=torch.rand(n_day, 3, size, size, generator=g),
        day_targets=make_targets(n_day, g),
        night_images=0.3 * torch.rand(n_night, 3, size, size, generator=g),
        night_targets=make_targets(n_night, g),
        pair_day_images=pair_day,
        pair_night_images=pair_night,
        pair_targets=make_targets(n_pair, g),
        pair_ids=[pair_id_offset + i for i in range(n_pair)],
    )


def pair_batch_from(batch: ThreeStreamBatch) -> PairBatch:
    return PairBatch(batch.pair_day_images, batch.pair_night_images, batch.pair_targets, batch.pair_ids)


def stub_ssl_encoder(crops: torch.Tensor) -> torch.Tensor:
    """Stand-in for DINOv2: a fixed, weight-free crop descriptor."""
    return F.adaptive_avg_pool2d(crops, 4).flatten(1)


def small_config(**cpp_overrides) -> ScopeConfig:
    cfg = ScopeConfig()
    cfg.schedule.lr_warmup_iters = 1   # reach the base learning rate immediately in tiny tests
    cfg.cpp.sparse_min_count = 1
    for key, value in cpp_overrides.items():
        setattr(cfg.cpp, key, value)
    return cfg
