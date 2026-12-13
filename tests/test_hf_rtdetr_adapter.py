"""SCOPE on a public RT-DETR implementation (HuggingFace transformers), randomly initialised, on CPU.

No weights are downloaded and nothing is trained to convergence: these tests check that the adapter
reads the right tensors from the real RT-DETR code path and that one SCOPE iteration back-propagates
through it.
"""
import math

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("scipy")

from helpers import make_batch, make_pair_images, make_targets, pair_batch_from, small_config  # noqa: E402
from scope_core.adapters.hf_rtdetr import build_hf_rtdetr, build_tiny_hf_rtdetr  # noqa: E402
from scope_core.data import PairBatch  # noqa: E402
from scope_core.interface import DetectorAdapter, gather_matched  # noqa: E402
from scope_core.pdc import evaluate_pdc  # noqa: E402
from scope_core.trainer import ScopeTrainer  # noqa: E402


def test_adapter_reads_regular_queries_only_in_training_mode(gen):
    torch.manual_seed(0)
    adapter = build_tiny_hf_rtdetr(num_labels=3, num_queries=20, d_model=32)
    assert isinstance(adapter, DetectorAdapter) and adapter.feature_dim == 32 and adapter.num_classes == 3
    batch = make_batch(gen, size=128)
    adapter.train()
    out = adapter.forward_stream(batch.day_images, batch.day_targets)
    # contrastive-denoising queries are split off: exactly num_queries object queries remain
    assert out.logits.shape == (2, 20, 3) and out.boxes.shape == (2, 20, 4) and out.query_features.shape == (2, 20, 32)
    # the feature is the last decoder layer output: the last class head maps it to the returned logits
    head = adapter.model.model.decoder.class_embed[-1]
    assert torch.allclose(head(out.query_features), out.logits, atol=1e-5)
    assert torch.all((out.boxes >= 0) & (out.boxes <= 1))
    for (q_idx, g_idx), target in zip(out.matches, batch.day_targets):
        n = int(target["labels"].numel())
        assert len(q_idx) == n == len(set(q_idx.tolist())) and sorted(g_idx.tolist()) == list(range(n))
        assert int(q_idx.max()) < 20
    assert math.isfinite(float(out.det_loss)) and out.det_loss.requires_grad
    keys = set(out.det_loss_dict)
    assert {"loss_vfl", "loss_bbox", "loss_giou"} <= keys                      # last layer
    assert any("_aux_" in k for k in keys) and any("_dn_" in k for k in keys)  # auxiliary and denoising terms


def test_adapter_eval_mode_and_hungarian_matching_are_deterministic(gen):
    torch.manual_seed(0)
    adapter = build_tiny_hf_rtdetr()
    batch = make_batch(gen, size=128)
    adapter.eval()
    with torch.no_grad():
        a = adapter.forward_stream(batch.day_images, batch.day_targets, compute_loss=False)
        b = adapter.forward_stream(batch.day_images, batch.day_targets, compute_loss=False)
    assert a.det_loss is None and torch.equal(a.logits, b.logits)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a.matches, b.matches))
    matched = gather_matched(a, batch.day_targets, (128, 128))
    assert matched.num == sum(int(t["labels"].numel()) for t in batch.day_targets)


def test_scope_trains_through_the_public_rtdetr_code_path(gen):
    torch.manual_seed(0)
    cfg = small_config(t_freeze=1)
    cfg.projection.in_dim = 32
    adapter = build_tiny_hf_rtdetr(num_labels=3, num_queries=20, d_model=32)
    detector_keys = set(adapter.state_dict())
    trainer = ScopeTrainer(adapter, cfg)
    batches = [make_batch(gen, size=128, pair_id_offset=i) for i in range(2)]

    logs = trainer.warmup_step(batches[0])                                       # Stage 1
    assert math.isfinite(logs["loss"]) and all(p.grad is None for p in trainer.aux.projection.parameters())
    trainer.initialize_prototypes([pair_batch_from(b) for b in batches])         # Stage 2
    assert trainer.aux.prototypes.initialized

    head_before = {k: v.clone() for k, v in trainer.aux.projection.state_dict().items()}
    decoder_before = adapter.model.model.decoder.layers[-1].final_layer_norm.weight.clone()
    backbone_before = next(adapter.backbone_parameters()).clone()
    history = [trainer.joint_step(b) for b in batches]                           # Stage 3
    for step in history:
        assert all(math.isfinite(v) for v in step.values())
        assert math.isclose(step["loss"], step["det"] + 0.5 * step["scoc/scoc"] + 0.05 * step["cpp/cpp"], rel_tol=1e-4)
    assert [h["prototypes_refreshed"] for h in history] == [0.0, 1.0]
    assert any(not torch.equal(head_before[k], v) for k, v in trainer.aux.projection.state_dict().items())
    assert not torch.equal(decoder_before, adapter.model.model.decoder.layers[-1].final_layer_norm.weight)
    assert not torch.equal(backbone_before, next(adapter.backbone_parameters()))
    assert set(adapter.state_dict()) == detector_keys                            # the deployed detector is unchanged

    day, night = make_pair_images(2, 128, gen)
    result = evaluate_pdc(trainer.deployed_detector(), [PairBatch(day, night, make_targets(2, gen))], cfg.pdc)
    assert 0.0 <= result.pdc <= 1.0
    if result.availability_joint > 0:
        assert math.isclose(result.pdc, result.availability_joint * result.stability, rel_tol=1e-9)


def test_auxiliary_losses_alone_reach_the_decoder(gen):
    torch.manual_seed(0)
    cfg = small_config()
    cfg.projection.in_dim = 32
    adapter = build_tiny_hf_rtdetr()
    trainer = ScopeTrainer(adapter, cfg, use_weight_ema=False)
    batch = make_batch(gen, size=128)
    trainer.initialize_prototypes([pair_batch_from(batch)])
    adapter.train()
    out_d = adapter.forward_stream(batch.pair_day_images, batch.pair_targets)
    out_n = adapter.forward_stream(batch.pair_night_images, batch.pair_targets)
    out_r = adapter.forward_stream(batch.day_images, batch.day_targets)
    m_d, m_n = (gather_matched(o, batch.pair_targets, (128, 128)) for o in (out_d, out_n))
    m_r = gather_matched(out_r, batch.day_targets, (128, 128))
    weight = adapter.model.model.decoder.layers[-1].final_layer_norm.weight
    l_scoc, _ = trainer.criterion.scoc(m_d, m_n, torch.ones(m_d.num))
    l_cpp, _, _ = trainer.criterion.cpp(m_r)
    for loss in (l_scoc, l_cpp):
        (grad,) = torch.autograd.grad(loss, weight, retain_graph=True)
        assert float(grad.abs().sum()) > 0


def test_default_r50_configuration_runs_one_scope_iteration(gen):
    """Public RT-DETR at its default R50 size (300 queries, 6 decoder layers, d_model 256), random weights."""
    torch.manual_seed(0)
    cfg = small_config()
    adapter = build_hf_rtdetr(num_labels=3)
    assert adapter.feature_dim == cfg.projection.in_dim == 256 and adapter.config.num_queries == 300
    trainer = ScopeTrainer(adapter, cfg, use_weight_ema=False)
    batch = make_batch(gen, size=256, n_day=1, n_night=1, n_pair=1)
    trainer.initialize_prototypes([pair_batch_from(batch)])
    adapter.train()
    out = adapter.forward_stream(batch.pair_day_images, batch.pair_targets)
    assert out.logits.shape == (1, 300, 3) and out.query_features.shape == (1, 300, 256)
    logs = trainer.joint_step(batch)
    assert all(math.isfinite(v) for v in logs.values()) and logs["grad_norm"] > 0
    n_aux = sum(p.numel() for p in trainer.aux.parameters())
    assert n_aux == 2 * 256 * 512                                                # training-only parameters
