"""Pair validity (paper Sec. 4.4) and image-level screening (Sec. 6.1.1)."""
import math

import torch
import torch.nn.functional as F

from helpers import stub_ssl_encoder
from scope_core.box_ops import cxcywh_to_xyxy, elementwise_iou
from scope_core.config import ScreeningConfig, ValidityConfig
from scope_core.screening import (CandidatePair, box_preservation_test, build_candidate, curate, nested_budget_subset,
                                  night_likelihood, screen_candidates, select_training_pool)
from scope_core.validity import (ObservabilityCalibrator, ValidityEstimator, combine_validity, content_fidelity,
                                 exposure_ratios, gradient_magnitude, local_contrast, night_observability,
                                 raw_observability_cues, roi_align_crops, validity_mass_stats)

SAME_BOX = torch.tensor([[0.5, 0.5, 0.2, 0.2]])


# ------------------------------------------------------------------------------ content fidelity
def test_fidelity_is_half_one_plus_cosine():
    f = torch.tensor([[1.0, 0.0]])
    q_same, cos, iou = content_fidelity(f, f, SAME_BOX, SAME_BOX)
    assert math.isclose(float(q_same), 1.0, abs_tol=1e-6) and math.isclose(float(cos), 1.0, abs_tol=1e-6)
    q_orth, _, _ = content_fidelity(f, torch.tensor([[0.0, 1.0]]), SAME_BOX, SAME_BOX)
    q_opp, _, _ = content_fidelity(f, -f, SAME_BOX, SAME_BOX)
    assert math.isclose(float(q_orth), 0.5, abs_tol=1e-6) and math.isclose(float(q_opp), 0.0, abs_tol=1e-6)


def test_geometric_gate_is_a_strict_threshold_on_cross_view_iou():
    f = torch.tensor([[1.0, 0.0]])
    box_d = torch.tensor([[0.50, 0.5, 0.2, 0.2]])
    box_n = torch.tensor([[0.53, 0.5, 0.2, 0.2]])
    iou = float(elementwise_iou(cxcywh_to_xyxy(box_d), cxcywh_to_xyxy(box_n)))
    assert 0.7 < iou < 0.8
    assert float(content_fidelity(f, f, box_d, box_n, tau_geom=0.7)[0]) > 0.99      # passes the default gate
    assert float(content_fidelity(f, f, box_d, box_n, tau_geom=iou)[0]) == 0.0      # IoU > tau is strict
    far = torch.tensor([[0.60, 0.5, 0.2, 0.2]])                                     # IoU = 1/3
    assert float(content_fidelity(f, f, box_d, far, tau_geom=0.7)[0]) == 0.0        # identical content, gate fails


# -------------------------------------------------------------------------------- observability
def test_observability_matches_equation():
    cues = torch.tensor([[0.6, 0.4, 0.9, 0.2, 0.1], [0.1, 0.2, 0.3, 0.8, 0.0]])
    b = (1.0, 1.0, 1.0, 1.5, 1.5)
    expected = torch.sigmoid(cues[:, 0] + cues[:, 1] + cues[:, 2] - 1.5 * cues[:, 3] - 1.5 * cues[:, 4])
    assert torch.allclose(night_observability(cues, b), expected)


def test_observability_range_and_monotonicity(gen):
    cues = torch.rand(500, 5, generator=gen)
    q = night_observability(cues)
    # with normalised cues and b = (1, 1, 1, 1.5, 1.5) the argument lies in [-3, 3]
    assert torch.all(q >= torch.sigmoid(torch.tensor(-3.0)) - 1e-6) and torch.all(q <= torch.sigmoid(torch.tensor(3.0)) + 1e-6)
    base = torch.full((1, 5), 0.5)
    for index, sign in enumerate((+1, +1, +1, -1, -1)):   # contrast, gradient, confidence up; exposure failures down
        bumped = base.clone()
        bumped[0, index] = 0.9
        assert sign * float(night_observability(bumped) - night_observability(base)) > 0


def test_calibrator_is_min_max_on_the_calibration_subset(gen):
    raw = torch.rand(200, 5, generator=gen) * torch.tensor([1.0, 0.3, 1.0, 1.0, 1.0]) + torch.tensor([0.0, 0.1, 0.0, 0.0, 0.0])
    calib = ObservabilityCalibrator().fit(raw)
    normed = calib.transform(raw)
    assert torch.allclose(normed.amin(0), torch.zeros(5), atol=1e-6) and torch.allclose(normed.amax(0), torch.ones(5), atol=1e-6)
    outside = calib.transform(torch.tensor([[5.0, 5.0, 5.0, -5.0, -5.0]]))
    assert outside.tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0]]            # clipped to the calibrated range
    untouched = ObservabilityCalibrator(normalize=(True, True, False, True, True)).fit(raw).transform(raw)
    assert torch.allclose(untouched[:, 2], raw[:, 2])


def test_cues_on_synthetic_crops():
    black, white = torch.zeros(1, 32, 32), torch.ones(1, 32, 32)
    edge = torch.cat([torch.zeros(1, 32, 16), torch.ones(1, 32, 16)], dim=2)
    assert float(local_contrast(black)) < 1e-3 and float(local_contrast(white)) < 1e-3
    assert float(local_contrast(edge)) > 0.99                           # Michelson contrast of a 0/1 edge
    assert float(gradient_magnitude(black)) < 1e-5 and float(gradient_magnitude(edge)) > 0.05
    assert exposure_ratios(black)[0].item() == 1.0 and exposure_ratios(black)[1].item() == 0.0   # nearly black crop
    assert exposure_ratios(white)[0].item() == 0.0 and exposure_ratios(white)[1].item() == 1.0   # saturated crop
    under, over = exposure_ratios(edge)
    assert math.isclose(float(under), 0.5) and math.isclose(float(over), 0.5)


def test_roi_align_crops_shape_and_content():
    image = torch.zeros(3, 100, 200)
    image[:, 40:60, 80:120] = 1.0                                        # a bright 40x20 patch
    crops = roi_align_crops(image, torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]), size=224)
    assert crops.shape == (2, 3, 224, 224)
    assert float(crops[0].mean()) > 0.95 and float(crops[1].mean()) < 0.05


# ------------------------------------------------------------------------------------ validity
def test_validity_is_an_and_gate_in_unit_interval(gen):
    q_fid, q_obs = torch.rand(300, generator=gen), torch.rand(300, generator=gen)
    q_fid[:50] = 0.0
    v = combine_validity(q_fid, q_obs)
    assert torch.allclose(v, q_fid * q_obs)
    assert torch.all((v >= 0) & (v <= 1)) and torch.all(v <= torch.minimum(q_fid, q_obs) + 1e-7)
    assert torch.all(v[:50] == 0)                                        # failed fidelity suppresses the pair
    assert torch.all(combine_validity(q_fid, torch.zeros(300)) == 0)     # so does an unobservable night crop
    assert torch.all(combine_validity(torch.ones(300), torch.ones(300)) == 1)
    assert not combine_validity(q_fid.requires_grad_(True), q_obs).requires_grad   # detached


def test_gate_variants_of_the_ablation(gen):
    q_fid, q_obs = torch.rand(20, generator=gen), torch.rand(20, generator=gen)
    assert torch.all(combine_validity(q_fid, q_obs, "none") == 1)
    assert torch.equal(combine_validity(q_fid, q_obs, "fid"), q_fid)
    assert torch.equal(combine_validity(q_fid, q_obs, "obs"), q_obs)
    hard = combine_validity(q_fid, q_obs, "product", hard_threshold=0.5)
    assert torch.equal(hard, ((q_fid * q_obs) >= 0.5).float())


def test_validity_mass_statistics(gen):
    assert validity_mass_stats(torch.ones(1412))["effective_number"] == 1412           # v = 1: N_eff = N
    v = torch.rand(1000, generator=gen)
    stats = validity_mass_stats(v)
    assert math.isclose(stats["effective_number"], float(v.sum()) ** 2 / float((v * v).sum()), rel_tol=1e-6)
    # v in [0,1] implies sum(v) <= N_eff <= N, the ordering visible in the paper's gate table
    assert stats["validity_mass"] <= stats["effective_number"] <= stats["num_objects"]
    assert math.isclose(stats["mean_validity"], float(v.mean()), rel_tol=1e-6)


def _estimator():
    calibration = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.25, 1.0, 1.0, 1.0]])
    return ValidityEstimator(stub_ssl_encoder, ObservabilityCalibrator().fit(calibration), ValidityConfig())


def test_validity_estimator_separates_the_regimes(gen):
    day = torch.rand(3, 96, 96, generator=gen)
    gt = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    conf = torch.tensor([0.9])
    est = _estimator()
    faithful = est(day, (0.6 * day).clamp(0, 1), gt, gt, gt, conf)                    # dimmed copy, boxes agree
    assert float(faithful.q_fid) > 0.95 and 0 < float(faithful.v) <= 1
    assert math.isclose(float(faithful.v), float(faithful.q_fid * faithful.q_obs), rel_tol=1e-6)
    drift = est(day, (0.6 * day).clamp(0, 1), gt, gt, torch.tensor([[0.8, 0.5, 0.4, 0.4]]), conf)
    assert float(drift.v) == 0.0                                                      # geometric gate fails
    dark = est(day, torch.zeros_like(day), gt, gt, gt, torch.tensor([0.02]))          # nearly black night crop
    assert float(dark.q_obs) < float(faithful.q_obs) and float(dark.v) < float(faithful.v)
    assert dark.cues_raw[0, 3].item() == 1.0                                          # R_under = 1
    glare = est(day, torch.ones_like(day), gt, gt, gt, conf)                          # saturated night crop
    assert float(glare.q_obs) < float(faithful.q_obs)


def test_raw_cues_order_and_shape(gen):
    night = torch.rand(3, 64, 64, generator=gen)
    cues = raw_observability_cues(night, torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.3, 0.3, 0.2, 0.2]]), torch.tensor([0.7, 0.1]))
    assert cues.shape == (2, 5) and torch.allclose(cues[:, 2], torch.tensor([0.7, 0.1]))
    assert torch.all((cues[:, 3:] >= 0) & (cues[:, 3:] <= 1))


# ------------------------------------------------------------------------------------ screening
def test_box_preservation_matches_by_class_and_highest_overlap():
    gt_boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]])
    gt_labels = torch.tensor([0, 1])
    det_boxes = torch.tensor([
        [0.30, 0.30, 0.2, 0.2],    # perfect box, wrong class for object 0
        [0.31, 0.30, 0.2, 0.2],    # right class, IoU ~ 0.905
        [0.35, 0.30, 0.2, 0.2],    # right class, lower IoU
        [0.70, 0.70, 0.2, 0.2],    # object 1, exact
    ])
    det_labels = torch.tensor([1, 0, 0, 1])
    result = box_preservation_test(gt_boxes, gt_labels, det_boxes, det_labels, 0.85)
    assert math.isclose(float(result.object_iou[0]), 0.19 / 0.21, rel_tol=1e-4)   # the same-class best, not the exact wrong-class box
    assert result.object_pass.tolist() == [True, True] and result.image_pass


def test_image_passes_only_if_every_object_passes():
    gt_boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]])
    gt_labels = torch.tensor([0, 0])
    dets = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.74, 0.7, 0.2, 0.2]])            # second object drifted: IoU = 2/3
    result = box_preservation_test(gt_boxes, gt_labels, dets, torch.tensor([0, 0]), 0.85)
    assert result.object_pass.tolist() == [True, False] and not result.image_pass
    none = box_preservation_test(gt_boxes, gt_labels, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), 0.85)
    assert not none.image_pass                                                    # an erased object fails the image


def test_night_likelihood_is_a_two_prompt_softmax(gen):
    night_text, day_text = torch.randn(16, generator=gen), torch.randn(16, generator=gen)
    images = torch.randn(10, 16, generator=gen)
    p_night = night_likelihood(images, night_text, day_text)
    p_day = night_likelihood(images, day_text, night_text)
    assert torch.all((p_night >= 0) & (p_night <= 1)) and torch.allclose(p_night + p_day, torch.ones(10), atol=1e-6)
    assert float(night_likelihood(night_text, night_text, day_text)) > 0.5
    manual = torch.softmax(100.0 * torch.stack([F.cosine_similarity(images[0], night_text, dim=0),
                                                F.cosine_similarity(images[0], day_text, dim=0)]), dim=0)[0]
    assert math.isclose(float(p_night[0]), float(manual), rel_tol=1e-4, abs_tol=1e-6)


def test_curation_pipeline_counts_ranking_and_nesting(gen):
    # 521 candidates as in the paper; the pass pattern is synthetic.
    night = torch.rand(521, generator=gen)
    boxes_ok = torch.rand(521, generator=gen) > 0.3
    candidates = [CandidatePair(str(i), float(night[i]), bool(boxes_ok[i])) for i in range(521)]
    cfg = ScreeningConfig()
    passed = screen_candidates(candidates, cfg)
    assert len(passed) == int(((night > 0.7) & boxes_ok).sum())
    assert all(c.boxes_preserved and c.night_likelihood > 0.7 for c in passed)       # both tests, strict thresholds
    out = curate(candidates, ScreeningConfig(top_k=100))
    pool = out["pool"]
    assert out["num_candidates"] == 521 and len(pool) == min(100, len(passed))
    scores = [c.night_likelihood for c in pool]
    assert scores == sorted(scores, reverse=True)                                    # ranked by night-likelihood
    assert min(scores) >= max([c.night_likelihood for c in passed if c not in pool], default=0.0)
    s20, s50 = nested_budget_subset(pool, 20), nested_budget_subset(pool, 50)
    assert [c.pair_id for c in s50[:20]] == [c.pair_id for c in s20]                 # nested budget subsets
    order = torch.randperm(len(pool), generator=gen).tolist()
    r20, r50 = nested_budget_subset(pool, 20, order), nested_budget_subset(pool, 50, order)
    assert {c.pair_id for c in r20} <= {c.pair_id for c in r50}
    assert select_training_pool(passed, 10**6) == sorted(passed, key=lambda c: c.night_likelihood, reverse=True)


def test_build_candidate_runs_the_box_test():
    gt = torch.tensor([[0.3, 0.3, 0.2, 0.2]])
    ok = build_candidate("a", gt, torch.tensor([0]), gt.clone(), torch.tensor([0]), night_prob=0.9)
    bad = build_candidate("b", gt, torch.tensor([0]), gt.clone(), torch.tensor([2]), night_prob=0.9)   # class changed
    assert ok.boxes_preserved and not bad.boxes_preserved
    assert [c.pair_id for c in screen_candidates([ok, bad])] == ["a"]
