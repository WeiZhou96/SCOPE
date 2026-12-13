"""Numerical checks of the paper's formal statements (Propositions 1-3, Lemma 1).

These do not reproduce any experiment. They check that the implemented quantities behave as the
propositions say they must, on synthetic tensors.
"""
import math

import torch
import torch.nn.functional as F

from helpers import random_boxes
from scope_core.config import PdcConfig
from scope_core.pdc import pdc_score, temperature_scale
from scope_core.postprocess import rtdetr_topk_postprocess
from scope_core.scoc import objectness, relative_class_distribution, symmetric_kl


# ------------------------------------------------- Proposition 1: blindness of stratified ranking
def test_temperature_scaling_preserves_the_sigmoid_ranking_and_the_retained_set(gen):
    logits = 2 * torch.randn(300, 3, generator=gen).double()
    boxes = random_boxes(300, gen).double()
    reference = rtdetr_topk_postprocess(logits, boxes, top_k=300)
    for temperature in (0.5, 2.0, 7.0):
        scaled = rtdetr_topk_postprocess(temperature_scale(logits, temperature), boxes, top_k=300)
        # same retained query-class entries, same order, same assigned classes, same boxes:
        # everything a stratified ranking metric can read (Sec. 3.2)
        assert torch.equal(scaled["query"], reference["query"]) and torch.equal(scaled["labels"], reference["labels"])
        assert torch.equal(scaled["boxes"], reference["boxes"])
        assert torch.equal(scaled["query"][:100], reference["query"][:100])         # COCO's 100-detection cap
        assert torch.equal(temperature_scale(logits, temperature).argmax(-1), logits.argmax(-1))


def test_softmax_ranking_is_not_invariant():
    # Sec. 3.2: a detector that ranks by softmax probability falls outside the proposition.
    logits = torch.tensor([[2.0, 0.0, 0.0], [5.0, 4.5, -5.0]], dtype=torch.double)
    boxes = torch.zeros(2, 4, dtype=torch.double)
    first = lambda t, ranking: int(rtdetr_topk_postprocess(temperature_scale(logits, t), boxes, 1, ranking)["query"][0])
    assert first(1.0, "softmax") == 0 and first(4.0, "softmax") == 1               # the order flips with T
    assert first(1.0, "sigmoid") == first(4.0, "sigmoid") == first(0.25, "sigmoid") == 1


def test_paired_discrepancies_move_with_temperature_while_ranking_does_not(gen):
    logits_d = 2 * torch.randn(200, 3, generator=gen).double() + 1.0
    logits_n = logits_d + 0.5 * torch.randn(200, 3, generator=gen).double()
    boxes = random_boxes(200, gen).double()
    results = {t: pdc_score(logits_d, temperature_scale(logits_n, t), boxes, boxes) for t in (0.5, 1.0, 2.0)}
    stabilities = [results[t].stability for t in (0.5, 1.0, 2.0)]
    assert max(stabilities) - min(stabilities) > 1e-3                              # conditional stability moves
    one = logits_n[:1]
    skl = [float(symmetric_kl(logits_d[:1], temperature_scale(one, t))) for t in (0.25, 0.5, 1.0, 2.0, 4.0)]
    gap = [float((objectness(logits_d[:1]) - objectness(temperature_scale(one, t))).abs()) for t in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert len({round(x, 9) for x in skl}) == 5 and len({round(x, 9) for x in gap}) == 5   # non-degenerate ranges


def test_temperature_limits_of_softmax_and_confidence():
    night = torch.tensor([[1.5, -0.5, 0.2]], dtype=torch.double)
    cold = relative_class_distribution(temperature_scale(night, 1e-3))
    hot = relative_class_distribution(temperature_scale(night, 1e6))
    assert torch.allclose(cold, torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.double), atol=1e-9)    # one-hot at argmax
    assert torch.allclose(hot, torch.full((1, 3), 1 / 3, dtype=torch.double), atol=1e-5)           # uniform
    assert math.isclose(float(objectness(temperature_scale(night, 1e6))), 0.5, abs_tol=1e-5)       # sigma(0)
    assert math.isclose(float(objectness(temperature_scale(night, 1e-3))), 1.0, abs_tol=1e-9)      # a_max > 0
    assert math.isclose(float(objectness(temperature_scale(-night.abs(), 1e-3))), 0.0, abs_tol=1e-9)  # a_max < 0


def test_night_availability_grows_with_temperature(gen):
    # Appendix C.1: tau_obj is applied to the rescaled night scores, so availability changes with T.
    # For tau_obj < 1/2, sigma(a_max / T) is non-decreasing in T when a_max < 0 and stays above 1/2 otherwise.
    logits_d = 2 * torch.randn(500, 3, generator=gen).double() + 2.0
    logits_n = 2 * torch.randn(500, 3, generator=gen).double() - 3.0
    boxes = random_boxes(500, gen).double()
    avail = [pdc_score(logits_d, temperature_scale(logits_n, t), boxes, boxes).availability_night for t in (0.5, 1.0, 2.0)]
    assert avail[0] <= avail[1] <= avail[2] and avail[0] < avail[2]


# ---------------------------------------------------- Proposition 2: ingredients of the inequality
def test_pinsker_step_with_symmetric_kl(gen):
    a, b = 3 * torch.randn(2000, 3, generator=gen).double(), 3 * torch.randn(2000, 3, generator=gen).double()
    tv = 0.5 * (relative_class_distribution(a) - relative_class_distribution(b)).abs().sum(-1)
    skl = symmetric_kl(a, b)
    assert torch.all(tv <= torch.sqrt(0.5 * skl) + 1e-12)             # TV <= sqrt(KL/2) <= sqrt(SKL/2)
    v = torch.rand(2000, generator=gen).double()
    weighted = lambda x: float((v * x).sum() / v.sum())
    assert weighted(tv) <= math.sqrt(0.5 * weighted(skl)) + 1e-12      # Jensen on the validity-weighted mean


# ------------------------------------------------------ Proposition 3: contamination robustness
def test_contamination_bound_on_random_mixtures(gen):
    cap = 2.0                                                          # Lambda, the bound of the monitoring loss
    for _ in range(200):
        n_f, n_b = 40, 25
        v_f = 0.5 + 0.5 * torch.rand(n_f, generator=gen).double()      # faithful pairs: mostly kept
        v_b = 0.4 * torch.rand(n_b, generator=gen).double()            # contaminated pairs: mostly rejected
        l_f, l_b = cap * torch.rand(n_f, generator=gen).double(), cap * torch.rand(n_b, generator=gen).double()
        eta = float(0.6 * torch.rand((), generator=gen))
        eps_f, eps_b = float((1 - v_f).mean()), float(v_b.mean())
        risk_f = float(l_f.mean())
        risk_v = float(((1 - eta) * (v_f * l_f).mean() + eta * (v_b * l_b).mean())
                       / ((1 - eta) * v_f.mean() + eta * v_b.mean()))
        bound = cap * (eps_f + eta * eps_b / ((1 - eta) * (1 - eps_f) + eta * eps_b))
        assert abs(risk_v - risk_f) <= bound + 1e-12


def test_perfect_gate_recovers_the_faithful_risk(gen):
    l_f, l_b = torch.rand(30, generator=gen).double(), 5 + torch.rand(30, generator=gen).double()
    v = torch.cat([torch.ones(30), torch.zeros(30)]).double()          # eps_F = eps_B = 0
    risk_v = float((v * torch.cat([l_f, l_b])).sum() / v.sum())
    assert math.isclose(risk_v, float(l_f.mean()), rel_tol=1e-12)


# ------------------------------------------------------------ Lemma 1: prototypes as coupling pivots
def test_prototype_pivot_bounds_the_day_night_mean_gap(gen):
    for _ in range(100):
        d = 16
        pivot = F.normalize(torch.randn(d, generator=gen), dim=0).double()
        spread_d, spread_n = float(torch.rand((), generator=gen)), float(torch.rand((), generator=gen))
        u_d = F.normalize(pivot + spread_d * torch.randn(200, d, generator=gen).double(), dim=-1)
        u_n = F.normalize(pivot + spread_n * torch.randn(200, d, generator=gen).double(), dim=-1)
        gamma = max(float((u_d - pivot).pow(2).sum(-1).mean()), float((u_n - pivot).pow(2).sum(-1).mean()))
        assert float((u_d.mean(0) - u_n.mean(0)).norm()) <= 2 * math.sqrt(gamma) + 1e-12
