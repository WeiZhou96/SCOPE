"""Batch containers, the three-stream sampler and the paired augmentation (Algorithm 1 and Sec. 6.3)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import torch
from torch import Tensor


@dataclass
class ThreeStreamBatch:
    """One training iteration: a real-day batch, a real-night batch and a paired batch.

    Images are (B, 3, H, W) in [0, 1]; targets follow ``scope_core.interface``. The two views of the
    paired stream share ``pair_targets`` (the night side reuses the daytime annotations, Sec. 6.1.1).
    ``pair_validity`` holds the fixed weights v_{i,o}, one tensor per pair; ``None`` means v = 1.
    """

    day_images: Optional[Tensor] = None
    day_targets: Optional[list[dict]] = None
    night_images: Optional[Tensor] = None
    night_targets: Optional[list[dict]] = None
    pair_day_images: Optional[Tensor] = None
    pair_night_images: Optional[Tensor] = None
    pair_targets: Optional[list[dict]] = None
    pair_validity: Optional[list[Tensor]] = None
    pair_ids: Optional[list] = None


@dataclass
class PairBatch:
    """A batch of day/night pairs for Stage 2 and for PDC evaluation."""

    day_images: Tensor
    night_images: Tensor
    targets: list[dict]
    pair_ids: Optional[list] = None
    night_targets: Optional[list[dict]] = None  # only for repeated-object evaluation (protocol P-iv)


def paired_horizontal_flip(day_image: Tensor, night_image: Tensor, boxes_cxcywh: Tensor, flip: bool,
                           ) -> tuple[Tensor, Tensor, Tensor]:
    """Horizontal flip shared by the two views of a pair, so that boxes stay in correspondence (Sec. 6.3).

    This is the only augmentation of the paired stream. Boxes are normalised (cx, cy, w, h).
    """
    if not flip:
        return day_image, night_image, boxes_cxcywh
    boxes = boxes_cxcywh.clone()
    boxes[..., 0] = 1.0 - boxes[..., 0]
    return day_image.flip(-1), night_image.flip(-1), boxes


def sample_shared_flip(p: float = 0.5, generator: Optional[torch.Generator] = None) -> bool:
    return bool(torch.rand((), generator=generator) < p)


class ThreeStreamSampler:
    """Index sampler at the fixed ratio |B_rd| : |B_rn| : |B_p| = 4 : 4 : 1 (Sec. 6.3).

    Yields ``(day_indices, night_indices, pair_indices)`` per iteration, sized for one process
    (multiply ``ratio`` by the number of GPUs for the global batch: 32 / 32 / 8 on 8 GPUs, Sec. 6.3).
    Implementation detail (not stated in the paper): for three streams of different length, one epoch
    is one pass over the real-day set and the shorter streams are reshuffled and cycled.
    """

    def __init__(self, num_day: int, num_night: int, num_pair: int, ratio: Sequence[int] = (4, 4, 1),
                 seed: int = 0) -> None:
        self.sizes = (num_day, num_night, num_pair)
        self.ratio = tuple(int(r) for r in ratio)
        self.generator = torch.Generator().manual_seed(seed)
        self._pools: list[list[int]] = [[], [], []]

    def __len__(self) -> int:
        return math.ceil(self.sizes[0] / self.ratio[0]) if self.sizes[0] > 0 else 0

    def _draw(self, stream: int, count: int) -> list[int]:
        size = self.sizes[stream]
        if size == 0:
            return []
        out: list[int] = []
        while len(out) < count:
            if not self._pools[stream]:
                self._pools[stream] = torch.randperm(size, generator=self.generator).tolist()
            out.append(self._pools[stream].pop())
        return out

    def __iter__(self) -> Iterator[tuple[list[int], list[int], list[int]]]:
        for _ in range(len(self)):
            yield tuple(self._draw(s, self.ratio[s]) for s in range(3))  # type: ignore[misc]
