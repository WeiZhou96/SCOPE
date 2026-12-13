"""End-to-end smoke test on the fake detector.

screening -> Stage 1 (L_det) -> calibration + Stage 2 (validity, prototype init) -> Stage 3
(L_det + lambda_1 L_scoc + lambda_2 L_cpp, one backward step and more) -> PDC on held-out pairs and on
synthetic paired predictions. Nothing here is a real image or a number from the paper.
"""
import math

import torch

from helpers import make_batch, make_pair_images, make_targets, pair_batch_from, small_config, stub_ssl_encoder
from scope_core.adapters import FakeDetectorAdapter
from scope_core.config import PdcConfig
from scope_core.data import PairBatch
from scope_core.interface import gather_matched
from scope_core.pdc import collect_paired_predictions, evaluate_pdc, pdc_score, symmetric_factor_decomposition
from scope_core.scoc import objectness
from scope_core.screening import build_candidate, curate
from scope_core.trainer import ScopeTrainer
from scope_core.validity import ObservabilityCalibrator, ValidityEstimator, raw_observability_cues, validity_mass_stats


def test_end_to_end_pipeline(gen):
    torch.manual_seed(0)
    cfg = small_config(t_freeze=1)
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32)
    trainer = ScopeTrainer(adapter, cfg)

    # ---- curation of candidate pairs (image-level screening) --------------------------------
    batches = [make_batch(gen, pair_id_offset=i) for i in range(4)]
    candidates = []
    for i, batch in enumerate(batches):
        target = batch.pair_targets[0]
        det_boxes = target["boxes"].clone()
        if i == 3:
            det_boxes[0, 0] += 0.3                      # one object moved in the generated night image
        candidates.append(build_candidate(batch.pair_ids[0], target["boxes"], target["labels"], det_boxes,
                                          target["labels"], night_prob=0.75 + 0.05 * i))
    curated = curate(candidates, cfg.screening)
    kept = {c.pair_id for c in curated["pool"]}
    assert kept == {0, 1, 2} and curated["num_passed"] == 3
    train_batches = [b for b in batches if b.pair_ids[0] in kept]

    # ---- Stage 1: detector warm-up on L_det ---------------------------------------------------
    for batch in train_batches:
        logs = trainer.warmup_step(batch)
        assert math.isfinite(logs["loss"])

    # ---- calibration of the observability cues on held-out real images -----------------------
    adapter.eval()
    raw = []
    with torch.no_grad():
        for batch in train_batches:
            out = adapter.forward_stream(batch.night_images, batch.night_targets, compute_loss=False)
            matched = gather_matched(out, batch.night_targets, (64, 64))
            conf = torch.split(objectness(matched.logits), [int(t["labels"].numel()) for t in batch.night_targets])
            for image, target, s in zip(batch.night_images, batch.night_targets, conf):
                raw.append(raw_observability_cues(image, target["boxes"], s, cfg.validity))
    calibrator = ObservabilityCalibrator(cfg.validity.normalize_cues).fit(torch.cat(raw))
    estimator = ValidityEstimator(stub_ssl_encoder, calibrator, cfg.validity)

    # ---- Stage 2: validity weights and provisional prototypes --------------------------------
    store = trainer.initialize_prototypes([pair_batch_from(b) for b in train_batches], validity_estimator=estimator)
    all_v = torch.cat(list(store.values()))
    assert set(store) == kept and torch.all((all_v >= 0) & (all_v <= 1))
    stats = validity_mass_stats(all_v)
    assert 0 < stats["validity_mass"] <= stats["effective_number"] + 1e-9 <= stats["num_objects"] + 1e-9
    assert trainer.aux.prototypes.initialized

    # ---- Stage 3: joint training, backward and parameter update ------------------------------
    before = {k: v.clone() for k, v in adapter.state_dict().items()}
    head_before = {k: v.clone() for k, v in trainer.aux.projection.state_dict().items()}
    protos_before = trainer.aux.prototypes.prototypes.clone()
    history = [trainer.joint_step(batch) for batch in train_batches]
    for logs in history:
        assert all(math.isfinite(v) for v in logs.values())
        assert math.isclose(logs["loss"], logs["det"] + cfg.objective.lambda1 * logs["scoc/scoc"]
                            + cfg.objective.lambda2 * logs["cpp/cpp"], rel_tol=1e-5)
        assert logs["scoc/scoc"] >= 0 and logs["cpp/cpp"] >= 0 and logs["grad_norm"] > 0
    assert [h["prototypes_refreshed"] for h in history] == [0.0, 1.0, 1.0]            # T_freeze = 1
    assert any(not torch.equal(before[k], v) for k, v in adapter.state_dict().items())
    assert any(not torch.equal(head_before[k], v) for k, v in trainer.aux.projection.state_dict().items())
    assert not torch.equal(protos_before, trainer.aux.prototypes.prototypes)
    assert trainer.stage3_iter == 3 and trainer.global_iter == 6

    # ---- PDC on held-out pairs with the trained (fake) detector -------------------------------
    held_day, held_night = make_pair_images(3, 64, gen)
    held = [PairBatch(held_day, held_night, make_targets(3, gen))]
    result = evaluate_pdc(trainer.deployed_detector(), held, cfg.pdc)
    n_objects = sum(int(t["labels"].numel()) for t in held[0].targets)
    assert result.num_objects == n_objects and 0.0 <= result.pdc <= 1.0
    if result.availability_joint > 0:
        assert math.isclose(result.pdc, result.availability_joint * result.stability, rel_tol=1e-9)
    same_view = evaluate_pdc(trainer.deployed_detector(), [PairBatch(held_day, held_day, held[0].targets)], cfg.pdc)
    if same_view.availability_joint > 0:
        assert math.isclose(same_view.stability, 1.0, abs_tol=1e-9)                   # identical views: fully stable
    assert same_view.pdc >= result.pdc - 1e-9
    overlap = collect_paired_predictions(trainer.deployed_detector(), held, PdcConfig(matching="box_overlap"))
    assert 0.0 <= overlap.score(PdcConfig(matching="box_overlap")).pdc <= 1.0


def test_repeated_object_protocol_reads_each_view_against_its_own_boxes(gen):
    # Protocol P-iv: one participant, two frames of one camera, two annotations (Sec. 5.2).
    torch.manual_seed(0)
    adapter = FakeDetectorAdapter(num_classes=3, num_queries=12, dim=32)
    day, night = make_pair_images(2, 64, gen)
    day_targets = make_targets(2, gen)
    night_targets = [{"labels": t["labels"].clone(), "boxes": (t["boxes"] + 0.004).clamp(0, 1), "orig_size": t["orig_size"]}
                     for t in day_targets]
    preds = collect_paired_predictions(adapter, [PairBatch(day, night, day_targets, night_targets=night_targets)])
    n = sum(int(t["labels"].numel()) for t in day_targets)
    assert preds.logits_d.shape == (n, 3) and preds.boxes_n.shape == (n, 4)
    assert torch.allclose(preds.gt_boxes_n, torch.cat([t["boxes"] for t in night_targets]))
    assert not torch.allclose(preds.gt_boxes_d, preds.gt_boxes_n)
    assert 0.0 <= preds.score().pdc <= 1.0
    small = preds.scales == 0                                            # subgroup scores (e.g. small objects)
    if bool(small.any()):
        assert 0.0 <= preds.score(mask=small).pdc <= 1.0


def test_pdc_on_synthetic_paired_predictions(gen):
    n = 361                                                    # size of the paper's held-out object set, values synthetic
    logits_d = 2 * torch.randn(n, 3, generator=gen) + 1.5
    boxes_d = torch.cat([0.2 + 0.6 * torch.rand(n, 2, generator=gen), 0.05 + 0.2 * torch.rand(n, 2, generator=gen)], 1)

    def night(noise_logit, noise_box, n_missed):
        logits_n = logits_d + noise_logit * torch.randn(n, 3, generator=gen)
        logits_n[:n_missed] = -9.0
        boxes_n = boxes_d + noise_box * torch.randn(n, 4, generator=gen)
        boxes_n[:, 2:] = boxes_n[:, 2:].clamp(min=0.01)
        return logits_n, boxes_n

    logits_u, boxes_u = night(1.5, 0.03, 30)
    logits_s, boxes_s = night(0.3, 0.005, 10)
    unstable = pdc_score(logits_d, logits_u, boxes_d, boxes_u)
    stable = pdc_score(logits_d, logits_s, boxes_d, boxes_s)
    for result in (unstable, stable):
        assert 0.0 <= result.pdc <= 1.0
        assert math.isclose(result.pdc, result.availability_joint * result.stability, rel_tol=1e-9)
        assert set(result.component_means) == {"class", "localization", "confidence"}
    assert stable.pdc > unstable.pdc and stable.stability > unstable.stability
    assert stable.availability_joint > unstable.availability_joint
    parts = symmetric_factor_decomposition(unstable.availability_joint, unstable.stability,
                                           stable.availability_joint, stable.stability)
    assert math.isclose(parts["stability_part"] + parts["availability_part"], stable.pdc - unstable.pdc, abs_tol=1e-9)
    assert parts["stability_part"] > 0 and parts["availability_part"] > 0
