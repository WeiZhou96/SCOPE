"""PDC (paper Sec. 5, Proposition 4 and Appendix C.5)."""
import math

import pytest
import torch

from helpers import random_boxes
from scope_core.config import PdcConfig
from scope_core.matching import match_by_box_overlap
from scope_core.pdc import (decision_flip_rates, find_repeated_object_candidates, gt_overlap_mask, jensen_shannon,
                            matched_box_switch_rate, paired_discrepancy, pdc_score, symmetric_factor_decomposition)
from scope_core.scoc import objectness, symmetric_kl


def _random_pairs(n, gen, shift=1.0):
    logits_d = 2 * torch.randn(n, 3, generator=gen)
    logits_n = logits_d + shift * torch.randn(n, 3, generator=gen)
    boxes_d = random_boxes(n, gen)
    boxes_n = boxes_d + 0.02 * torch.randn(n, 4, generator=gen)
    boxes_n[:, 2:] = boxes_n[:, 2:].clamp(min=0.01)
    return logits_d, logits_n, boxes_d, boxes_n


# ----------------------------------------------------------------- Proposition 4 (i), (ii), (iii)
def test_pdc_is_one_on_identical_available_predictions(gen):
    logits = 2 * torch.randn(50, 3, generator=gen) + 3.0            # every object clears tau_obj
    boxes = random_boxes(50, gen)
    result = pdc_score(logits, logits.clone(), boxes, boxes.clone())
    assert math.isclose(result.pdc, 1.0, abs_tol=1e-12)
    assert result.availability_joint == 1.0 and math.isclose(result.stability, 1.0, abs_tol=1e-12)


def test_pdc_stays_in_unit_interval(gen):
    for shift in (0.0, 0.5, 3.0, 30.0):
        result = pdc_score(*_random_pairs(200, gen, shift))
        assert 0.0 <= result.pdc <= 1.0
        assert torch.all((result.per_object >= 0) & (result.per_object <= 1))


def test_pdc_equals_one_only_without_any_discrepancy(gen):
    logits = 2 * torch.randn(20, 3, generator=gen) + 3.0
    boxes = random_boxes(20, gen)
    shifted_box = boxes.clone()
    shifted_box[0, 0] += 0.01
    assert pdc_score(logits, logits, boxes, shifted_box).pdc < 1.0          # IoU < 1 for one object
    other_class = logits.clone()
    other_class[0] = other_class[0].flip(0) + torch.tensor([0.3, 0.0, -0.3])
    assert pdc_score(logits, other_class, boxes, boxes).pdc < 1.0           # p^d != p^n
    confident = logits + 1.0                                                # same softmax, different confidence
    result = pdc_score(logits, confident, boxes, boxes)
    assert math.isclose(result.component_means["class"], 0.0, abs_tol=1e-12) and result.pdc < 1.0
    failing = logits.clone()
    failing[0] = -10.0
    assert pdc_score(failing, failing, boxes, boxes).pdc < 1.0              # an objectness failure


def test_pdc_is_non_increasing_in_each_discrepancy():
    logits = torch.tensor([[2.0, 0.0, -1.0]], dtype=torch.double)
    box = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.double)
    # localisation: slide the night box away
    loc = [pdc_score(logits, logits, box, box + torch.tensor([[dx, 0.0, 0.0, 0.0]])).pdc for dx in (0.0, 0.02, 0.05, 0.1, 0.3)]
    assert all(b <= a + 1e-12 for a, b in zip(loc, loc[1:])) and loc[-1] < loc[0]
    # class: lower a non-maximal night logit (objectness unchanged, D_SKL grows)
    cls = [pdc_score(logits, logits + torch.tensor([[0.0, -t, 0.0]]), box, box).pdc for t in (0.0, 0.5, 1.0, 2.0, 4.0)]
    assert all(b <= a + 1e-12 for a, b in zip(cls, cls[1:])) and cls[-1] < cls[0]
    # confidence: shift all night logits by a constant (softmax unchanged, |s^d - s^n| grows)
    conf = [pdc_score(logits, logits - c, box, box).pdc for c in (0.0, 0.5, 1.0, 2.0)]
    assert all(b <= a + 1e-12 for a, b in zip(conf, conf[1:])) and conf[-1] < conf[0]


# -------------------------------------------------------------------- definition and aggregation
def test_delta_is_the_equal_weight_sum_of_three_components():
    logits_d = torch.tensor([[2.0, 0.0, -1.0]], dtype=torch.double)
    logits_n = torch.tensor([[0.5, 1.0, -1.0]], dtype=torch.double)
    box_d = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.double)
    box_n = torch.tensor([[0.6, 0.5, 0.2, 0.2]], dtype=torch.double)       # IoU = 1/3
    delta, comps = paired_discrepancy(logits_d, logits_n, box_d, box_n)
    skl = float(symmetric_kl(logits_d, logits_n))
    conf = abs(float(objectness(logits_d) - objectness(logits_n)))
    assert math.isclose(float(comps["localization"]), 2 / 3, rel_tol=1e-9)
    assert math.isclose(float(delta), (skl + 2 / 3 + conf) / 3, rel_tol=1e-9)        # w_c = w_b = w_s = 1/3
    result = pdc_score(logits_d, logits_n, box_d, box_n)
    assert math.isclose(result.pdc, 1 - min(1.0, float(delta)), rel_tol=1e-9)
    weighted, _ = paired_discrepancy(logits_d, logits_n, box_d, box_n, weights=(0.5, 0.25, 0.25))
    assert math.isclose(float(weighted), 0.5 * skl + 0.25 * 2 / 3 + 0.25 * conf, rel_tol=1e-9)


def test_failing_object_contributes_exactly_one_and_pdc_factorises(gen):
    logits_d, logits_n, boxes_d, boxes_n = _random_pairs(300, gen)
    logits_d, logits_n = logits_d + 2.0, logits_n + 2.0
    logits_n[:40] = -8.0            # night-side failures
    logits_d[30:60] = -8.0          # day-side failures (10 objects fail in both views)
    result = pdc_score(logits_d, logits_n, boxes_d, boxes_n)
    assert torch.all(result.per_object[:60] == 1.0)
    # Eq. (35): PDC = (1 - rho_fail)(1 - mean clipped Delta over jointly available objects)
    assert math.isclose(result.pdc, result.availability_joint * result.stability, rel_tol=1e-12)
    assert math.isclose(result.availability_joint, 1 - result.rho_fail, rel_tol=1e-12)
    assert math.isclose(result.mean_clipped_discrepancy, 1 - result.pdc, rel_tol=1e-12)
    # availability is joint: a failure in either view removes the object (Sec. 5.1)
    assert result.availability_joint <= min(result.availability_day, result.availability_night)
    assert result.availability_joint >= result.availability_day + result.availability_night - 1 - 1e-12
    assert math.isclose(result.availability_night, 1 - 40 / 300) and math.isclose(result.availability_day, 1 - 30 / 300)
    assert math.isclose(result.availability_joint, 1 - 60 / 300)


def test_object_missed_in_both_views_is_unavailable_not_stable():
    logits = torch.full((4, 3), -9.0)                       # identical, consistent misses
    box = torch.tensor([[0.5, 0.5, 0.2, 0.2]]).repeat(4, 1)
    result = pdc_score(logits, logits, box, box)
    assert result.pdc == 0.0 and result.availability_joint == 0.0 and math.isnan(result.stability)


def test_clipping_and_the_no_clip_variant(gen):
    logits_d = torch.tensor([[12.0, -12.0, -12.0], [3.0, 0.0, 0.0]])
    logits_n = torch.tensor([[-12.0, 12.0, -12.0], [3.0, 0.0, 0.0]])       # a confident class flip, D_SKL ~ 48
    box = torch.tensor([[0.5, 0.5, 0.2, 0.2]]).repeat(2, 1)
    clipped = pdc_score(logits_d, logits_n, box, box)
    assert clipped.per_object.tolist() == [1.0, 0.0] and math.isclose(clipped.pdc, 0.5)
    assert math.isclose(clipped.clip_active_fraction, 0.5)
    unclipped = pdc_score(logits_d, logits_n, box, box, PdcConfig(clip=None))
    assert unclipped.pdc < 0 < clipped.pdc                  # without the clip the unbounded SKL leaves [0, 1]
    for _ in range(3):                                      # the clip can only raise the score
        pairs = _random_pairs(100, gen, shift=4.0)
        assert pdc_score(*pairs, PdcConfig(clip=None)).pdc <= pdc_score(*pairs).pdc + 1e-12


def test_symmetric_factor_split_reproduces_the_arithmetic_of_the_text():
    # Sec. 5.1: Day+Night 0.923 x 0.693, SCOPE 0.971 x 0.813 -> 0.114 (stability) + 0.036 (availability) = 0.150
    parts = symmetric_factor_decomposition(0.923, 0.693, 0.971, 0.813)
    assert round(parts["stability_part"], 3) == 0.114 and round(parts["availability_part"], 3) == 0.036
    assert round(parts["total"], 3) == 0.150
    assert math.isclose(parts["stability_part"] + parts["availability_part"], parts["total"], abs_tol=1e-12)   # no residual
    assert round(0.923 * 0.693, 2) == 0.64 and round(0.971 * 0.813, 2) == 0.79


def test_symmetric_factor_split_has_no_residual_in_general(gen):
    for a1, s1, a2, s2 in torch.rand(50, 4, generator=gen).double().tolist():
        parts = symmetric_factor_decomposition(a1, s1, a2, s2)
        assert math.isclose(parts["stability_part"] + parts["availability_part"], a2 * s2 - a1 * s1, abs_tol=1e-12)


# ------------------------------------------------------------------------- robustness variants
def test_jensen_shannon_variant_is_bounded(gen):
    a, b = 6 * torch.randn(500, 3, generator=gen).double(), 6 * torch.randn(500, 3, generator=gen).double()
    js = jensen_shannon(a, b)
    assert torch.all(js >= -1e-12) and torch.all(js <= math.log(2) + 1e-9)
    assert torch.allclose(jensen_shannon(a, a), torch.zeros(500).double(), atol=1e-12)
    boxes = random_boxes(500, gen)
    result = pdc_score(a + 8, b + 8, boxes, boxes, PdcConfig(divergence="js"))
    assert result.clip_active_fraction == 0.0               # (ln 2 + 0 + 1)/3 < 1: the clip is never reached


def test_higher_objectness_threshold_cannot_raise_availability(gen):
    pairs = _random_pairs(400, gen)
    joint = [pdc_score(*pairs, PdcConfig(tau_obj=t)).availability_joint for t in (0.01, 0.05, 0.30, 0.60)]
    assert all(b <= a for a, b in zip(joint, joint[1:])) and joint[-1] < joint[0]


def test_matching_by_box_overlap_alone():
    gt = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.9, 0.1, 0.1]])
    boxes = torch.tensor([
        [0.30, 0.30, 0.2, 0.2],     # q0: exact duplicate of object 0 but below tau_obj
        [0.32, 0.30, 0.2, 0.2],     # q1: confident, IoU ~ 0.82 with object 0
        [0.70, 0.70, 0.2, 0.2],     # q2: confident, object 1
        [0.85, 0.85, 0.2, 0.2],     # q3: confident, far from everything (IoU < 0.5)
    ])
    logits = torch.tensor([[-6.0, -6.0, -6.0], [2.0, -3.0, -3.0], [-3.0, 1.0, -3.0], [0.5, 0.5, 0.5]])
    assert match_by_box_overlap(logits, boxes, gt, tau_obj=0.05, min_iou=0.5).tolist() == [1, 2, -1]
    # without the score filter the match falls on the low-scoring duplicate (Appendix C.5)
    assert match_by_box_overlap(logits, boxes, gt, tau_obj=0.0, min_iou=0.5).tolist() == [0, 2, -1]


def test_forced_unavailable_objects_count_as_failures(gen):
    logits_d, logits_n, boxes_d, boxes_n = _random_pairs(10, gen)
    logits_d, logits_n = logits_d + 4.0, logits_n + 4.0
    missing = torch.zeros(10, dtype=torch.bool)
    missing[:3] = True
    result = pdc_score(logits_d, logits_n, boxes_d, boxes_n, forced_unavailable_n=missing)
    assert math.isclose(result.availability_night, 0.7) and torch.all(result.per_object[:3] == 1.0)


def test_switch_rate_and_gt_overlap_restriction():
    a = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]])
    b = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]])       # second object: boxes describe different regions
    assert matched_box_switch_rate(a, b) == 0.5
    assert gt_overlap_mask(a, b, a, a).tolist() == [True, False]


def test_repeated_object_candidates_protocol_p_iv():
    day_boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1]])
    day_labels = torch.tensor([0, 0, 1])
    night_boxes = torch.tensor([[0.705, 0.7, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1], [0.36, 0.3, 0.2, 0.2]])
    night_labels = torch.tensor([0, 0, 2, 0])                             # index 2: same place, other class
    pairs = find_repeated_object_candidates(day_boxes, day_labels, night_boxes, night_labels, hours_apart=10)
    assert sorted(pairs) == [(0, 1), (1, 0)]                              # same class and IoU > 0.8 only
    assert find_repeated_object_candidates(day_boxes, day_labels, night_boxes, night_labels, hours_apart=30) == []


def test_decision_level_flip_rates():
    targets = [{"boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]),
                "labels": torch.tensor([0, 1, 2])}]
    day = [{"boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]]), "labels": torch.tensor([0, 2])}]
    night = [{"boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]),
              "labels": torch.tensor([0, 1, 2])}]
    rates = decision_flip_rates(day, night, targets)
    # decided day: [yes, no (wrong class), no (missed)]; decided night: all -> two objects flip
    assert math.isclose(rates["decision_flip_rate"], 2 / 3)
    # detected in both views: objects 0 and 1; object 1 changes class between the views
    assert rates["num_detected_both"] == 2 and math.isclose(rates["class_flip_rate"], 0.5)


def test_empty_set_is_rejected():
    with pytest.raises(ValueError):
        pdc_score(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0, 4), torch.zeros(0, 4))
