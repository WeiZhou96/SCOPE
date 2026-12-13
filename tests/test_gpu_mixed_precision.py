"""SCOPE on a CUDA device with mixed precision (skipped when no GPU is available)."""
import math

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("scipy")

from helpers import make_batch, pair_batch_from, small_config  # noqa: E402
from scope_core.adapters.hf_rtdetr import build_tiny_hf_rtdetr  # noqa: E402
from scope_core.trainer import ScopeTrainer  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _to_cuda(batch):
    """Images on the GPU; the annotations stay on the CPU, as a data loader delivers them."""
    for name in ("day_images", "night_images", "pair_day_images", "pair_night_images"):
        setattr(batch, name, getattr(batch, name).cuda())
    return batch


def test_default_trainer_follows_the_detector_device(gen):
    torch.manual_seed(0)
    cfg = small_config(t_freeze=0)
    cfg.projection.in_dim = 32
    adapter = build_tiny_hf_rtdetr(num_labels=3, num_queries=20, d_model=32).cuda()
    trainer = ScopeTrainer(adapter, cfg, amp=True)
    assert all(p.is_cuda for p in trainer.aux.parameters()) and trainer.aux.prototypes.prototypes.is_cuda
    batch = _to_cuda(make_batch(gen, size=128))
    assert math.isfinite(trainer.warmup_step(batch)["loss"])               # Stage 1
    trainer.initialize_prototypes([pair_batch_from(batch)])                # Stage 2
    logs = trainer.joint_step(batch)                                       # Stage 3
    assert math.isfinite(logs["loss"]) and math.isfinite(logs["scoc/scoc"]) and math.isfinite(logs["cpp/cpp"])


def test_confident_queries_keep_matching_finite_under_autocast(gen):
    torch.manual_seed(0)
    adapter = build_tiny_hf_rtdetr(num_labels=3, num_queries=20, d_model=32).cuda().train()
    with torch.no_grad():                                                  # sigmoid(9) is exactly 1 in half precision
        adapter.model.model.decoder.class_embed[-1].bias.fill_(9.0)
    batch = _to_cuda(make_batch(gen, size=128))

    seen = []
    matcher = adapter.criterion.matcher
    original = matcher.forward

    def spy(outputs, targets):
        seen.append(outputs["logits"].dtype)
        return original(outputs, targets)

    matcher.forward = spy
    with torch.autocast("cuda"):
        out = adapter.forward_stream(batch.day_images, batch.day_targets)
    assert math.isfinite(float(out.det_loss)) and out.det_loss.dtype == torch.float32
    assert seen and all(dtype == torch.float32 for dtype in seen)          # SCOPE and the criterion match alike
