"""SCOC (paper Sec. 4.3): properties that follow from Eqs. (14)-(20)."""
import math

import torch
import torch.nn.functional as F

from helpers import random_boxes
from scope_core.config import ScocConfig
from scope_core.scoc import (infonce_day_to_night, objectness, objectness_gate, prediction_consistency,
                             relative_class_distribution, scoc_loss, symmetric_kl)


def _unit(n, d, g):
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


def test_objectness_is_max_foreground_sigmoid(gen):
    logits = 3 * torch.randn(50, 3, generator=gen)
    s = objectness(logits)
    assert torch.allclose(s, torch.sigmoid(logits).max(dim=-1).values)
    assert torch.all((s >= 0) & (s <= 1))


def test_symmetric_kl_matches_its_definition(gen):
    a, b = 2 * torch.randn(40, 3, generator=gen).double(), 2 * torch.randn(40, 3, generator=gen).double()
    p, q = relative_class_distribution(a), relative_class_distribution(b)
    kl_pq = (p * (p.log() - q.log())).sum(-1)
    kl_qp = (q * (q.log() - p.log())).sum(-1)
    assert torch.allclose(symmetric_kl(a, b), kl_pq + kl_qp, atol=1e-10)
    assert torch.allclose(symmetric_kl(a, b), symmetric_kl(b, a), atol=1e-12)        # symmetric
    assert torch.all(symmetric_kl(a, b) >= 0)


def test_symmetric_kl_zero_iff_same_distribution(gen):
    a = torch.randn(20, 3, generator=gen).double()
    assert torch.all(symmetric_kl(a, a) == 0)
    assert torch.allclose(symmetric_kl(a, a + 5.0), torch.zeros(20).double(), atol=1e-12)  # same softmax
    assert torch.all(symmetric_kl(a, a + torch.tensor([1.0, 0.0, 0.0])) > 0)


def test_prediction_consistency_is_zero_on_identical_paired_predictions(gen):
    logits, boxes = torch.randn(30, 3, generator=gen), random_boxes(30, gen)
    loss, comps = prediction_consistency(logits, logits.clone(), boxes, boxes.clone())
    assert torch.allclose(loss, torch.zeros(30), atol=1e-6)
    for value in comps.values():
        assert torch.allclose(value, torch.zeros(30), atol=1e-6)


def test_prediction_consistency_hand_computed_value():
    logits_d = torch.tensor([[2.0, 0.0, -1.0]], dtype=torch.double)
    logits_n = torch.tensor([[0.5, 1.0, -1.0]], dtype=torch.double)
    box_d = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.double)
    box_n = torch.tensor([[0.6, 0.5, 0.2, 0.2]], dtype=torch.double)   # shifted by half a width
    loss, comps = prediction_consistency(logits_d, logits_n, box_d, box_n, lambda_b=2.0, lambda_g=0.5, lambda_s=0.5)
    p, q = logits_d.softmax(-1), logits_n.softmax(-1)
    skl = float((p * (p / q).log()).sum() + (q * (q / p).log()).sum())
    conf = abs(1 / (1 + math.exp(-2.0)) - 1 / (1 + math.exp(-1.0)))   # |sigma(2) - sigma(1)| in double precision
    # ||b_d - b_n||_1 = 0.1; IoU = 1/3 and the enclosing box equals the union, so GIoU = 1/3.
    expected = skl + 2.0 * 0.1 + 0.5 * (1 - 1 / 3) + 0.5 * conf
    assert math.isclose(float(loss), expected, rel_tol=1e-9)
    assert math.isclose(float(comps["box_l1"]), 0.1, rel_tol=1e-9)
    assert math.isclose(float(comps["one_minus_giou"]), 2 / 3, rel_tol=1e-9)


def test_prediction_consistency_is_nonnegative_and_grows_with_each_term(gen):
    logits, boxes = torch.randn(64, 3, generator=gen), random_boxes(64, gen)
    other_logits, other_boxes = torch.randn(64, 3, generator=gen), random_boxes(64, gen)
    loss, _ = prediction_consistency(logits, other_logits, boxes, other_boxes)
    assert torch.all(loss >= 0)
    small, _ = prediction_consistency(logits, other_logits, boxes, other_boxes, 0.0, 0.0, 0.0)
    assert torch.all(loss >= small - 1e-6)   # the box and confidence terms only add


def test_infonce_positive_is_in_the_denominator(gen):
    u_d, u_n = _unit(12, 16, gen), _unit(12, 16, gen)
    loss = infonce_day_to_night(u_d, u_n, tau=0.1)
    assert torch.all(loss >= 0)                       # ratio <= 1 because the positive is in the sum (Sec. 4.3.2)
    single = infonce_day_to_night(u_d[:1], u_n[:1], tau=0.1)
    assert float(single) == 0.0                       # one object: numerator equals denominator


def test_infonce_closed_forms():
    tau, n = 0.1, 4
    eye = torch.eye(n, dtype=torch.double)
    # perfectly aligned positives, orthogonal negatives: -log(e^{1/tau} / (e^{1/tau} + (n-1)))
    loss = infonce_day_to_night(eye, eye, tau)
    assert torch.allclose(loss, torch.full((n,), math.log(1 + (n - 1) * math.exp(-1 / tau)), dtype=torch.double))
    # all embeddings identical: the positive is indistinguishable, loss = log n
    same = torch.ones(n, 3, dtype=torch.double) / math.sqrt(3)
    assert torch.allclose(infonce_day_to_night(same, same, tau), torch.full((n,), math.log(n), dtype=torch.double))


def test_infonce_matches_equation_and_is_day_anchored(gen):
    tau = 0.1
    u_d, u_n = _unit(6, 8, gen).double(), _unit(6, 8, gen).double()
    manual = torch.stack([
        -torch.log(torch.exp(u_d[k] @ u_n[k] / tau) / torch.exp(u_d[k] @ u_n.t() / tau).sum()) for k in range(6)])
    assert torch.allclose(infonce_day_to_night(u_d, u_n, tau), manual, atol=1e-10)
    assert not torch.allclose(infonce_day_to_night(u_d, u_n, tau), infonce_day_to_night(u_n, u_d, tau))


def _random_pair_inputs(n, gen):
    return (torch.randn(n, 3, generator=gen), torch.randn(n, 3, generator=gen), random_boxes(n, gen),
            random_boxes(n, gen), _unit(n, 16, gen), _unit(n, 16, gen))


def test_scoc_is_zero_when_the_two_views_agree_exactly(gen):
    cfg = ScocConfig(objectness_gate="off")
    logits, boxes, u = torch.randn(1, 3, generator=gen), random_boxes(1, gen), _unit(1, 16, gen)
    loss, _ = scoc_loss(logits, logits.clone(), boxes, boxes.clone(), u, u.clone(), torch.ones(1), cfg)
    assert abs(float(loss)) < 1e-6
    # several objects: the prediction-level part vanishes; what is left is the InfoNCE floor alone.
    logits, boxes, u = torch.randn(5, 3, generator=gen), random_boxes(5, gen), _unit(5, 16, gen)
    loss, logs = scoc_loss(logits, logits.clone(), boxes, boxes.clone(), u, u.clone(), torch.ones(5), cfg)
    assert abs(float(logs["pred"])) < 1e-6
    assert math.isclose(float(loss), float(infonce_day_to_night(u, u, 0.1).mean()), rel_tol=1e-5)


def test_scoc_aggregation_normalises_by_object_count_not_validity_mass(gen):
    inputs = _random_pair_inputs(8, gen)
    cfg = ScocConfig(objectness_gate="off")
    ones, _ = scoc_loss(*inputs, torch.ones(8), cfg)
    half, _ = scoc_loss(*inputs, torch.full((8,), 0.5), cfg)
    assert math.isclose(float(half), 0.5 * float(ones), rel_tol=1e-5)      # Eq. (20), 1/|O_p|
    # Sec. 4.3.3: the |O_p| and sum(v) normalisations differ exactly by the mean validity.
    v = torch.rand(8, generator=gen)
    by_count, _ = scoc_loss(*inputs, v, cfg)
    by_mass, _ = scoc_loss(*inputs, v, ScocConfig(objectness_gate="off", normalize="validity"))
    assert math.isclose(float(by_count), float(v.mean()) * float(by_mass), rel_tol=1e-5)


def test_scoc_weighted_sum_matches_per_object_definition(gen):
    logits_d, logits_n, boxes_d, boxes_n, u_d, u_n = _random_pair_inputs(7, gen)
    v = torch.rand(7, generator=gen)
    cfg = ScocConfig(objectness_gate="off")
    loss, _ = scoc_loss(logits_d, logits_n, boxes_d, boxes_n, u_d, u_n, v, cfg)
    l_pred, _ = prediction_consistency(logits_d, logits_n, boxes_d, boxes_n, cfg.lambda_b, cfg.lambda_g, cfg.lambda_s)
    l_roi = infonce_day_to_night(u_d, u_n, cfg.tau)
    expected = (v * (l_pred + cfg.alpha * l_roi)).sum() / 7
    assert math.isclose(float(loss), float(expected), rel_tol=1e-5)


def test_objectness_rule_zeroes_objects_below_tau_obj_on_either_view(gen):
    logits_d, logits_n, boxes_d, boxes_n, u_d, u_n = _random_pair_inputs(6, gen)
    logits_d, logits_n = logits_d + 2.0, logits_n + 2.0          # every query clearly above tau_obj ...
    logits_n[0] = -10.0                                          # ... except object 0 in the night view
    logits_d[1] = -10.0                                          # ... and object 1 in the day view
    gate = objectness_gate(logits_d, logits_n, 0.05)
    assert gate.tolist() == [False, False, True, True, True, True]
    gated, _ = scoc_loss(logits_d, logits_n, boxes_d, boxes_n, u_d, u_n, torch.ones(6), ScocConfig())
    manual_v = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    manual, _ = scoc_loss(logits_d, logits_n, boxes_d, boxes_n, u_d, u_n, manual_v, ScocConfig(objectness_gate="off"))
    assert math.isclose(float(gated), float(manual), rel_tol=1e-6)
    # boundary: a query exactly at tau_obj is not "below" it
    at_threshold = torch.logit(torch.tensor(0.05)).repeat(1, 3)
    assert bool(objectness_gate(at_threshold, at_threshold, float(torch.sigmoid(at_threshold).max())))


def test_validity_weight_boundaries_and_gradient_flow(gen):
    logits_d, logits_n, boxes_d, boxes_n, u_d, u_n = _random_pair_inputs(5, gen)
    for t in (logits_d, logits_n, boxes_d, boxes_n):
        t.requires_grad_(True)
    v = torch.tensor([0.0, 1.0, 0.3, 0.7, 1.0], requires_grad=True)
    cfg = ScocConfig(objectness_gate="off", use_feat=False)
    loss, _ = scoc_loss(logits_d, logits_n, boxes_d, boxes_n, u_d, u_n, v, cfg)
    loss.backward()
    assert v.grad is None                                   # v is fixed and detached (Secs. 3.1.1 and 4.4)
    assert torch.all(logits_d.grad[0] == 0) and torch.all(boxes_n.grad[0] == 0)   # v = 0: no supervision
    assert logits_d.grad[1].abs().sum() > 0 and logits_n.grad[1].abs().sum() > 0  # both views are trained
    zero, _ = scoc_loss(logits_d, logits_n, boxes_d, boxes_n, u_d, u_n, torch.zeros(5), ScocConfig(objectness_gate="off"))
    assert float(zero) == 0.0


def test_scoc_empty_batch_is_zero():
    e3, e4, e16 = torch.zeros(0, 3), torch.zeros(0, 4), torch.zeros(0, 16)
    loss, logs = scoc_loss(e3, e3, e4, e4, e16, e16, torch.zeros(0))
    assert float(loss) == 0.0 and int(logs["num_objects"]) == 0
