"""Overall objective (Sec. 4.6), Algorithm 1 (Sec. 4.7) and the schedule of Sec. 6.3, on the fake detector."""
import copy
import math

import pytest
import torch

from helpers import make_batch, pair_batch_from, small_config
from scope_core.adapters import FakeDetectorAdapter
from scope_core.config import ScopeConfig
from scope_core.data import ThreeStreamSampler, paired_horizontal_flip
from scope_core.interface import DetectorAdapter, gather_matched
from scope_core.objective import ScopeAuxiliary, ScopeCriterion
from scope_core.projection import ProjectionHead
from scope_core.trainer import ScopeTrainer, WeightEMA, build_optimizer, linear_warmup_factor


def _trainer(cfg=None, **kwargs):
    torch.manual_seed(0)
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32)
    return ScopeTrainer(adapter, cfg or small_config(), **kwargs)


def _snapshot(module):
    return {k: v.clone() for k, v in module.state_dict().items()}


def _changed(before, module):
    after = module.state_dict()
    return any(not torch.equal(before[k], after[k]) for k in before)


# ------------------------------------------------------------------------ interface and objective
def test_fake_detector_satisfies_the_interface(gen):
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32)
    assert isinstance(adapter, DetectorAdapter)
    batch = make_batch(gen)
    out = adapter.forward_stream(batch.day_images, batch.day_targets)
    assert out.logits.shape == (2, 12, 3) and out.boxes.shape == (2, 12, 4) and out.query_features.shape == (2, 12, 32)
    matched = gather_matched(out, batch.day_targets, (64, 64))
    total = sum(int(t["labels"].numel()) for t in batch.day_targets)
    assert matched.num == total and matched.features.shape == (total, 32)
    assert torch.equal(matched.labels, torch.cat([t["labels"] for t in batch.day_targets]))   # ground-truth order
    for (q_idx, _), target in zip(out.matches, batch.day_targets):
        assert len(set(q_idx.tolist())) == int(target["labels"].numel())                      # one query per object


def test_total_objective_is_det_plus_weighted_auxiliaries():
    cfg = ScopeConfig()
    criterion = ScopeCriterion(ScopeAuxiliary(cfg, 32), cfg)
    det, scoc, cpp = (torch.tensor(x, dtype=torch.double) for x in (3.0, 2.0, 4.0))
    assert math.isclose(float(criterion.total(det, scoc, cpp)), 3.0 + 0.5 * 2.0 + 0.05 * 4.0)   # Eq. (32)
    assert float(criterion.total(det)) == 3.0
    streams = {"real_day": torch.tensor(1.0), "real_night": torch.tensor(2.0), "pair_day": torch.tensor(0.5),
               "pair_night": torch.tensor(0.25)}
    assert float(criterion.detection(streams)) == 3.75                                          # Eq. (33)


def test_projection_head_shape_and_training_only_footprint(gen):
    head = ProjectionHead(256, 512, 256)
    assert [tuple(p.shape) for p in head.parameters()] == [(512, 256), (256, 512)]     # W1, W2, no bias (Eq. (13))
    assert sum(p.numel() for p in head.parameters()) == 2 * 256 * 512                  # ~0.26 M training-only weights
    u = head(torch.randn(7, 256, generator=gen))
    assert torch.allclose(u.norm(dim=-1), torch.ones(7), atol=1e-5)                    # l2-normalised
    cfg = ScopeConfig()
    aux = ScopeAuxiliary(cfg)
    assert aux.prototypes.prototypes.shape == (3, 3, 256)                              # 9 class-scale prototypes
    adapter = FakeDetectorAdapter()
    keys_before = set(adapter.state_dict())
    trainer = ScopeTrainer(adapter, small_config())
    assert set(adapter.state_dict()) == keys_before                                    # nothing attached to the detector
    assert not any("projection" in k or "prototype" in k for k in trainer.deployed_detector().state_dict())


# ------------------------------------------------------------------------------- schedule pieces
def test_learning_rate_schedule_and_parameter_groups():
    assert math.isclose(linear_warmup_factor(0, 2000), 1 / 2000)
    assert math.isclose(linear_warmup_factor(999, 2000), 0.5)
    assert linear_warmup_factor(1999, 2000) == 1.0 and linear_warmup_factor(50000, 2000) == 1.0   # constant afterwards
    cfg = ScopeConfig()
    adapter = FakeDetectorAdapter()
    aux = ScopeAuxiliary(cfg, adapter.feature_dim)
    optimizer = build_optimizer(adapter, aux, cfg.schedule)
    groups = {g["name"]: g for g in optimizer.param_groups}
    assert isinstance(optimizer, torch.optim.AdamW)
    assert groups["backbone"]["lr"] == 1e-5 and groups["detector"]["lr"] == 1e-4 and groups["scope_aux"]["lr"] == 1e-4
    assert all(g["weight_decay"] == 1e-4 for g in optimizer.param_groups)
    n_backbone = sum(p.numel() for p in adapter.backbone_parameters())
    assert sum(p.numel() for p in groups["backbone"]["params"]) == n_backbone
    n_all = sum(p.numel() for p in adapter.detector_parameters()) + sum(p.numel() for p in aux.parameters())
    assert sum(p.numel() for g in optimizer.param_groups for p in g["params"]) == n_all            # no duplicates


def test_three_stream_sampler_keeps_the_4_4_1_ratio():
    sampler = ThreeStreamSampler(num_day=10124, num_night=6521, num_pair=200, ratio=(4, 4, 1), seed=0)
    assert len(sampler) == math.ceil(10124 / 4)
    seen_pairs = []
    for i, (day, night, pair) in enumerate(sampler):
        assert (len(day), len(night), len(pair)) == (4, 4, 1)
        seen_pairs.extend(pair)
        if i == 399:
            break
    assert sorted(seen_pairs[:200]) == list(range(200)) and sorted(seen_pairs[200:400]) == list(range(200))  # cycled


def test_paired_flip_is_shared_by_the_two_views(gen):
    day, night = torch.rand(3, 8, 10, generator=gen), torch.rand(3, 8, 10, generator=gen)
    boxes = torch.tensor([[0.2, 0.3, 0.1, 0.2]])
    d, n, b = paired_horizontal_flip(day, night, boxes, flip=True)
    assert torch.equal(d, day.flip(-1)) and torch.equal(n, night.flip(-1))
    assert torch.allclose(b, torch.tensor([[0.8, 0.3, 0.1, 0.2]]))
    d2, n2, b2 = paired_horizontal_flip(d, n, b, flip=True)
    assert torch.equal(d2, day) and torch.equal(n2, night) and torch.allclose(b2, boxes)
    assert paired_horizontal_flip(day, night, boxes, flip=False)[2] is boxes


def test_weight_ema_follows_the_decay_form():
    module = torch.nn.Linear(2, 2)
    ema = WeightEMA(module, decay=0.9999, warmups=2000)
    before = ema.module.weight.clone()
    with torch.no_grad():
        module.weight.add_(1.0)
    ema.update(module)
    d = 0.9999 * (1 - math.exp(-1 / 2000))
    assert torch.allclose(ema.module.weight, d * before + (1 - d) * module.weight, atol=1e-7)
    assert math.isclose(ema.decay_at(10 ** 7), 0.9999, rel_tol=1e-9)                  # the stated decay is the limit


# --------------------------------------------------------------------------------- Algorithm 1
def test_stage1_minimises_the_detection_loss_only(gen):
    trainer = _trainer()
    head_before, det_before = _snapshot(trainer.aux), _snapshot(trainer.adapter)
    logs = trainer.warmup_step(make_batch(gen))
    assert set(k for k in logs if k.startswith("det/")) == {"det/real_day", "det/real_night", "det/pair_day", "det/pair_night"}
    assert math.isclose(logs["loss"], sum(v for k, v in logs.items() if k.startswith("det/")), rel_tol=1e-5)
    assert _changed(det_before, trainer.adapter)
    # Sec. 4.7: no pair-consistency gradient reaches the projection head during warm-up
    assert not _changed(head_before, trainer.aux)
    assert all(p.grad is None for p in trainer.aux.projection.parameters())
    assert not trainer.aux.prototypes.initialized and trainer.stage3_iter == 0


def test_stage3_needs_stage2_first(gen):
    trainer = _trainer()
    with pytest.raises(RuntimeError):
        trainer.joint_step(make_batch(gen))


def test_stage2_initialises_prototypes_and_fixes_validity(gen):
    trainer = _trainer()
    batches = [make_batch(gen, pair_id_offset=i) for i in range(3)]
    weights = {b.pair_ids[0]: torch.rand(int(b.pair_targets[0]["labels"].numel()), generator=gen) for b in batches}
    store = trainer.initialize_prototypes([pair_batch_from(b) for b in batches],
                                          validity_fn=lambda pb: [weights[i] for i in pb.pair_ids])
    assert trainer.aux.prototypes.initialized
    assert torch.allclose(trainer.aux.prototypes.prototypes.norm(dim=-1), torch.ones(3, 3), atol=1e-5)
    assert set(store) == set(weights) and all(torch.equal(store[k], weights[k]) for k in weights)
    assert all(not v.requires_grad for v in store.values())
    assert trainer.adapter.training                                                   # mode restored after Stage 2


def test_prototypes_are_frozen_for_t_freeze_iterations_then_refreshed(gen):
    trainer = _trainer(small_config(t_freeze=2))
    batches = [make_batch(gen, pair_id_offset=i) for i in range(3)]                  # three distinct pairs
    trainer.initialize_prototypes([pair_batch_from(b) for b in batches])
    provisional = trainer.aux.prototypes.prototypes.clone()
    for step in range(2):                                                             # t = 0, 1 < T_freeze
        logs = trainer.joint_step(batches[step])
        assert logs["prototypes_refreshed"] == 0.0
        assert torch.equal(trainer.aux.prototypes.prototypes, provisional)
    logs = trainer.joint_step(batches[2])                                             # t = 2 >= T_freeze
    assert logs["prototypes_refreshed"] == 1.0 and trainer.stage3_iter == 3
    assert not torch.equal(trainer.aux.prototypes.prototypes, provisional)
    assert torch.allclose(trainer.aux.prototypes.prototypes.norm(dim=-1), torch.ones(3, 3), atol=1e-5)


def test_stage3_step_matches_the_objective_and_trains_head_and_detector(gen):
    trainer = _trainer()
    batch = make_batch(gen)
    trainer.initialize_prototypes([pair_batch_from(batch)])
    head_before, det_before = _snapshot(trainer.aux.projection), _snapshot(trainer.adapter)
    logs = trainer.joint_step(batch)
    expected = logs["det"] + 0.5 * logs["scoc/scoc"] + 0.05 * logs["cpp/cpp"]
    assert math.isclose(logs["loss"], expected, rel_tol=1e-5)
    assert math.isclose(logs["det"], sum(v for k, v in logs.items() if k.startswith("det/")), rel_tol=1e-5)
    assert _changed(head_before, trainer.aux.projection) and _changed(det_before, trainer.adapter)
    n_pair = sum(int(t["labels"].numel()) for t in batch.pair_targets)
    n_real = sum(int(t["labels"].numel()) for t in batch.day_targets + batch.night_targets)
    assert logs["scoc/num_objects"] == n_pair and logs["cpp/num_objects"] == n_real   # CPP reads real objects only


def test_zero_weights_recover_the_detection_only_control(gen):
    cfg = small_config()
    cfg.objective.lambda1 = cfg.objective.lambda2 = 0.0                               # Day+Night+PairDet (Sec. 6.2)
    trainer = _trainer(cfg)
    head_before = _snapshot(trainer.aux)
    logs = trainer.joint_step(make_batch(gen))
    assert math.isclose(logs["loss"], logs["det"], rel_tol=1e-6)
    assert not any(k.startswith(("scoc/", "cpp/")) for k in logs) and not _changed(head_before, trainer.aux)


def test_stored_validity_gates_the_paired_loss(gen):
    cfg = small_config()
    cfg.scoc.objectness_gate = "off"
    trainer = _trainer(cfg)
    batch = make_batch(gen)
    n = int(batch.pair_targets[0]["labels"].numel())
    trainer.initialize_prototypes([pair_batch_from(batch)], validity_fn=lambda pb: [torch.zeros(n)])
    logs = trainer.joint_step(batch)                                                  # weights looked up by pair id
    assert logs["scoc/scoc"] == 0.0 and logs["scoc/validity_mass"] == 0.0
    explicit = copy.copy(batch)
    explicit.pair_validity = [torch.ones(n)]
    assert trainer.joint_step(explicit)["scoc/scoc"] > 0.0


def test_warmup_gate_mode_folds_the_objectness_rule_into_the_stored_weights(gen):
    cfg = small_config()
    cfg.scoc.objectness_gate = "warmup"
    cfg.scoc.tau_obj = 0.999                 # no query of the untrained fake detector is this confident
    trainer = _trainer(cfg)
    batch = make_batch(gen)
    store = trainer.initialize_prototypes([pair_batch_from(batch)])
    assert all(float(v.sum()) == 0.0 for v in store.values())       # Sec. 4.3.1: below tau_obj on a view -> v = 0
    online = _trainer(small_config())                               # default: stored weights exclude the rule
    assert all(torch.all(v == 1) for v in online.initialize_prototypes([pair_batch_from(batch)]).values())


def test_scoc_gradient_reaches_the_detector_through_both_views(gen):
    trainer = _trainer()
    batch = make_batch(gen)
    trainer.initialize_prototypes([pair_batch_from(batch)])
    trainer.adapter.train()
    out_d = trainer.adapter.forward_stream(batch.pair_day_images, batch.pair_targets)
    out_n = trainer.adapter.forward_stream(batch.pair_night_images, batch.pair_targets)
    m_d = gather_matched(out_d, batch.pair_targets, (64, 64))
    m_n = gather_matched(out_n, batch.pair_targets, (64, 64))
    for view in ("day", "night"):
        keep_d = m_d if view == "day" else copy.copy(m_d)
        keep_n = m_n if view == "night" else copy.copy(m_n)
        if view == "day":
            keep_n.logits, keep_n.boxes, keep_n.features = m_n.logits.detach(), m_n.boxes.detach(), m_n.features.detach()
        else:
            keep_d.logits, keep_d.boxes, keep_d.features = m_d.logits.detach(), m_d.boxes.detach(), m_d.features.detach()
        loss, _ = trainer.criterion.scoc(keep_d, keep_n, torch.ones(m_d.num))
        grads = torch.autograd.grad(loss, list(trainer.adapter.detector.class_head.parameters()), retain_graph=True)
        assert sum(float(g.abs().sum()) for g in grads) > 0
