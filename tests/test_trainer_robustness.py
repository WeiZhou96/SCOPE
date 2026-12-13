"""Failure modes of a real training run: validity bookkeeping, skipped updates and edge inputs."""
import copy
import math

import pytest
import torch
import torch.nn.functional as F

from helpers import make_batch, make_pair_images, pair_batch_from, small_config
from scope_core.adapters import FakeDetectorAdapter
from scope_core.config import PdcConfig
from scope_core.cpp import INIT_BIN, INIT_GLOBAL, PrototypeMemory
from scope_core.data import PairBatch
from scope_core.pdc import collect_paired_predictions, decision_flip_rates
from scope_core.trainer import ScopeTrainer


def _trainer(cfg=None, **kwargs):
    torch.manual_seed(0)
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32)
    return ScopeTrainer(adapter, cfg or small_config(), **kwargs)


def _ungated_config(**cpp_overrides):
    cfg = small_config(**cpp_overrides)
    cfg.scoc.objectness_gate = "off"
    return cfg


def _num_pair_objects(batch) -> int:
    return int(batch.pair_targets[0]["labels"].numel())


# --------------------------------------------------------------------------- validity bookkeeping
def test_stage3_refuses_to_drop_stored_validity_weights(gen):
    trainer = _trainer(_ungated_config())
    batch = make_batch(gen)
    n = _num_pair_objects(batch)
    trainer.initialize_prototypes([pair_batch_from(batch)], validity_fn=lambda pb: [torch.zeros(n)])
    anonymous = copy.copy(batch)
    anonymous.pair_ids = None
    with pytest.raises(ValueError):                      # never a silent fall-back to v = 1
        trainer.joint_step(anonymous)
    assert trainer.joint_step(batch)["scoc/validity_mass"] == 0.0


def test_all_one_weights_need_no_pair_ids(gen):
    trainer = _trainer(_ungated_config())
    batch = make_batch(gen)
    trainer.initialize_prototypes([pair_batch_from(batch)])          # no validity source: v = 1 everywhere
    anonymous = copy.copy(batch)
    anonymous.pair_ids = None
    assert trainer.joint_step(anonymous)["scoc/validity_mass"] == _num_pair_objects(batch)


def test_duplicate_pair_ids_are_rejected_in_stage2(gen):
    trainer = _trainer()
    pair_batch = pair_batch_from(make_batch(gen))
    with pytest.raises(ValueError):
        trainer.initialize_prototypes([pair_batch, pair_batch])


def test_stored_weights_are_copies_with_one_value_per_object(gen):
    trainer = _trainer(_ungated_config())
    batch = make_batch(gen)
    n, pair_id = _num_pair_objects(batch), batch.pair_ids[0]
    weights = 0.1 + 0.8 * torch.rand(n, 1, generator=gen)            # a column vector is accepted and flattened
    store = trainer.initialize_prototypes([pair_batch_from(batch)], validity_fn=lambda pb: [weights])
    kept = store[pair_id].clone()
    assert kept.shape == (n,)
    weights.zero_()                                                  # the caller's tensor is not aliased
    assert torch.equal(store[pair_id], kept)
    assert math.isclose(trainer.joint_step(batch)["scoc/validity_mass"], float(kept.sum()), rel_tol=1e-5)
    explicit = copy.copy(batch)
    explicit.pair_validity = [torch.full((n, 1), 0.5)]
    assert math.isclose(trainer.joint_step(explicit)["scoc/validity_mass"], 0.5 * n, rel_tol=1e-5)


def test_wrong_number_of_weights_is_rejected(gen):
    trainer = _trainer(_ungated_config())
    batch = make_batch(gen)
    n = _num_pair_objects(batch)
    with pytest.raises(ValueError):
        trainer.initialize_prototypes([pair_batch_from(batch)], validity_fn=lambda pb: [torch.ones(n + 1)])
    trainer.initialize_prototypes([pair_batch_from(batch)])
    explicit = copy.copy(batch)
    explicit.pair_validity = [torch.ones(n + 1)]
    with pytest.raises(ValueError):
        trainer.joint_step(explicit)


# --------------------------------------------------------------------------------- skipped update
class _SkippingScaler:
    """A gradient scaler that found non-finite gradients: it skips the update and lowers its scale."""

    def __init__(self) -> None:
        self._scale = 1024.0

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer) -> None:
        pass

    def step(self, optimizer) -> None:
        pass

    def update(self) -> None:
        self._scale *= 0.5

    def get_scale(self) -> float:
        return self._scale


def test_skipped_update_advances_no_schedule_and_no_prototype(gen):
    trainer = _trainer(small_config(t_freeze=0))
    batch = make_batch(gen)
    trainer.initialize_prototypes([pair_batch_from(batch)])
    logs = trainer.joint_step(batch)
    assert logs["optimizer_stepped"] == 1.0 and logs["prototypes_refreshed"] == 1.0

    counters = (trainer.global_iter, trainer.stage3_iter, trainer.scheduler.last_epoch, trainer.weight_ema.updates)
    weights = {k: v.clone() for k, v in trainer.adapter.state_dict().items()}
    ema = {k: v.clone() for k, v in trainer.weight_ema.module.state_dict().items()}
    prototypes = trainer.aux.prototypes.prototypes.clone()
    trainer.scaler = _SkippingScaler()
    logs = trainer.joint_step(batch)
    assert logs["optimizer_stepped"] == 0.0 and logs["prototypes_refreshed"] == 0.0
    assert counters == (trainer.global_iter, trainer.stage3_iter, trainer.scheduler.last_epoch,
                        trainer.weight_ema.updates)
    assert all(torch.equal(weights[k], v) for k, v in trainer.adapter.state_dict().items())
    assert all(torch.equal(ema[k], v) for k, v in trainer.weight_ema.module.state_dict().items())
    assert torch.equal(prototypes, trainer.aux.prototypes.prototypes)


# ------------------------------------------------------------------------------------ edge inputs
def test_cancelling_embeddings_back_off_instead_of_giving_a_zero_prototype(gen):
    memory = PrototypeMemory(num_classes=2, num_scales=1, dim=4)
    first = F.normalize(torch.randn(5, 4, generator=gen), dim=-1)
    second = F.normalize(torch.randn(5, 4, generator=gen), dim=-1)
    u_d = torch.cat([first, second])
    u_n = torch.cat([-first, second])                    # class 0: day and night embeddings cancel exactly
    labels = torch.tensor([0] * 5 + [1] * 5)
    memory.init_from_pairs(u_d, u_n, torch.ones(10), labels, torch.zeros(10, dtype=torch.long), sparse_min_count=1)
    assert torch.allclose(memory.prototypes.norm(dim=-1), torch.ones(2, 1), atol=1e-5)
    assert int(memory.init_source[0, 0]) == INIT_GLOBAL and int(memory.init_source[1, 0]) == INIT_BIN


def test_pdc_collection_accepts_batches_without_objects(gen):
    torch.manual_seed(0)
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32).eval()
    day, night = make_pair_images(1, 64, gen)
    empty = {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4), "orig_size": (1080, 1920)}
    filled = pair_batch_from(make_batch(gen))
    n = int(filled.targets[0]["labels"].numel())
    for matching in ("hungarian", "box_overlap"):
        predictions = collect_paired_predictions(adapter, [PairBatch(day, night, [empty]), filled],
                                                 PdcConfig(matching=matching))
        assert predictions.labels.numel() == n and predictions.logits_d.shape == (n, 3)


def test_decision_flip_rates_with_empty_detections_and_ragged_inputs():
    target = {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([1])}
    hit = {"boxes": target["boxes"].clone(), "labels": torch.tensor([1])}
    nothing = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    rates = decision_flip_rates([hit], [nothing], [target])
    assert rates["decision_flip_rate"] == 1.0 and rates["num_detected_both"] == 0
    with pytest.raises(ValueError):
        decision_flip_rates([hit, hit], [nothing], [target])
