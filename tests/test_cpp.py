"""CPP (paper Sec. 4.5): prototype initialisation, EMA refresh and the pull / push loss."""
import math

import torch
import torch.nn.functional as F

from scope_core.cpp import (INIT_BIN, INIT_CLASS, INIT_GLOBAL, INIT_RANDOM, PrototypeMemory, cpp_loss,
                            nominal_initial_weight)


def _unit(n, d, g):
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


def _memory_with(protos: torch.Tensor) -> PrototypeMemory:
    memory = PrototypeMemory(protos.shape[0], protos.shape[1], protos.shape[2])
    memory.prototypes.copy_(protos)
    memory.init_source.fill_(INIT_BIN)
    return memory


# ------------------------------------------------------------------------------- initialisation
def test_init_is_the_validity_weighted_mean_of_the_two_views(gen):
    n, d, eps = 40, 16, 1e-6
    u_d, u_n = _unit(n, d, gen), _unit(n, d, gen)
    v = torch.rand(n, generator=gen)
    labels = torch.randint(0, 3, (n,), generator=gen)
    scales = torch.randint(0, 3, (n,), generator=gen)
    labels[:6], scales[:6] = 1, 2                                   # make sure bin (1, 2) is populated
    memory = PrototypeMemory(3, 3, d)
    memory.init_from_pairs(u_d, u_n, v, labels, scales, eps=eps, sparse_min_count=1)
    mask = (labels == 1) & (scales == 2)
    num = (v[mask, None] * 0.5 * (u_d[mask] + u_n[mask])).sum(0)
    expected = F.normalize(num / (v[mask].sum() + eps), dim=0)      # Eq. (27)
    assert torch.allclose(memory.prototypes[1, 2], expected, atol=1e-6)
    assert torch.allclose(memory.prototypes.norm(dim=-1), torch.ones(3, 3), atol=1e-5)   # on the unit sphere
    assert memory.initialized and int(memory.init_source[1, 2]) == INIT_BIN


def test_init_gives_zero_validity_objects_no_influence(gen):
    d = 8
    u_d, u_n = _unit(12, d, gen), _unit(12, d, gen)
    labels, scales = torch.zeros(12, dtype=torch.long), torch.zeros(12, dtype=torch.long)
    v = torch.ones(12)
    v[6:] = 0.0
    full, half = PrototypeMemory(1, 1, d), PrototypeMemory(1, 1, d)
    full.init_from_pairs(u_d, u_n, v, labels, scales, sparse_min_count=1)
    half.init_from_pairs(u_d[:6], u_n[:6], v[:6], labels[:6], scales[:6], sparse_min_count=1)
    assert torch.allclose(full.prototypes, half.prototypes, atol=1e-6)


def test_sparse_bins_back_off_to_class_then_global(gen):
    d = 8
    # class 0: 10 objects at scale 0, 1 at scale 1, none at scale 2; class 1: no objects at all.
    labels = torch.zeros(11, dtype=torch.long)
    scales = torch.tensor([0] * 10 + [1])
    u_d, u_n, v = _unit(11, d, gen), _unit(11, d, gen), torch.ones(11)
    memory = PrototypeMemory(2, 3, d)
    memory.init_from_pairs(u_d, u_n, v, labels, scales, sparse_min_count=5)
    class_proto = F.normalize((0.5 * (u_d + u_n)).sum(0) / (11 + 1e-6), dim=0)
    assert memory.init_source.tolist() == [[INIT_BIN, INIT_CLASS, INIT_CLASS], [INIT_GLOBAL] * 3]
    assert torch.allclose(memory.prototypes[0, 1], class_proto, atol=1e-6)        # class-only prototype
    assert torch.allclose(memory.prototypes[0, 2], class_proto, atol=1e-6)
    assert torch.allclose(memory.prototypes[1, 0], class_proto, atol=1e-6)        # global = all paired objects here
    empty = PrototypeMemory(2, 3, d)
    empty.init_from_pairs(u_d, u_n, torch.zeros(11), labels, scales)
    assert torch.all(empty.init_source == INIT_RANDOM)
    assert torch.allclose(empty.prototypes.norm(dim=-1), torch.ones(2, 3), atol=1e-5)


# ----------------------------------------------------------------------------------- EMA refresh
def test_ema_has_the_normalised_momentum_form(gen):
    d, m = 16, 0.99
    memory = _memory_with(_unit(9, d, gen).view(3, 3, d))
    before = memory.prototypes.clone()
    u = _unit(10, d, gen)
    labels, scales = torch.full((10,), 2), torch.full((10,), 1)
    memory.ema_update(u, labels, scales, momentum=m)
    expected = F.normalize(m * before[2, 1] + (1 - m) * u.mean(0), dim=0)        # Eq. (28)
    assert torch.allclose(memory.prototypes[2, 1], expected, atol=1e-6)
    assert math.isclose(float(memory.prototypes[2, 1].norm()), 1.0, abs_tol=1e-5)
    untouched = torch.ones(3, 3, dtype=torch.bool)
    untouched[2, 1] = False
    assert torch.equal(memory.prototypes[untouched], before[untouched])           # bins absent from the batch
    assert int(memory.num_updates[2, 1]) == 1 and int(memory.num_updates.sum()) == 1


def test_ema_limits_and_fixed_point(gen):
    d = 8
    protos = _unit(1, d, gen).view(1, 1, d)
    u = _unit(5, d, gen)
    labels = scales = torch.zeros(5, dtype=torch.long)
    frozen = _memory_with(protos)
    frozen.ema_update(u, labels, scales, momentum=1.0)                            # m = 1: nothing moves
    assert torch.allclose(frozen.prototypes, protos, atol=1e-6)
    replaced = _memory_with(protos)
    replaced.ema_update(u, labels, scales, momentum=0.0)                          # m = 0: the batch mean direction
    assert torch.allclose(replaced.prototypes[0, 0], F.normalize(u.mean(0), dim=0), atol=1e-6)
    fixed = _memory_with(protos)
    fixed.ema_update(protos.view(1, d).repeat(5, 1), labels, scales, momentum=0.99)   # batch mean = prototype
    assert torch.allclose(fixed.prototypes, protos, atol=1e-6)


def test_ema_slowly_replaces_the_provisional_direction(gen):
    # Sec. 4.5: the nominal weight of the initial direction after t updates is m^t.
    assert math.isclose(nominal_initial_weight(0.99, 500), 6.6e-3, rel_tol=0.01)
    assert math.isclose(nominal_initial_weight(0.99, 1000), 4.3e-5, rel_tol=0.01)
    d = 8
    init = F.normalize(torch.tensor([1.0] + [0.0] * (d - 1)), dim=0)
    target = F.normalize(torch.tensor([0.0, 1.0] + [0.0] * (d - 2)), dim=0)
    memory = _memory_with(init.view(1, 1, d))
    zeros = torch.zeros(1, dtype=torch.long)
    cos_to_target = []
    for _ in range(600):
        memory.ema_update(target[None], zeros, zeros, momentum=0.99)
        cos_to_target.append(float(memory.prototypes[0, 0] @ target))
    assert all(b >= a - 1e-7 for a, b in zip(cos_to_target, cos_to_target[1:]))   # monotone drift to the real data
    assert cos_to_target[-1] > 0.999 and float(memory.prototypes[0, 0] @ init) < 0.01


# ------------------------------------------------------------------------------------- the loss
def test_pull_is_squared_distance_and_a_cosine_objective(gen):
    d = 16
    protos = _unit(9, d, gen).view(3, 3, d)
    u = _unit(1, d, gen)
    far = cpp_loss(u, torch.tensor([1]), torch.tensor([2]), protos, delta=0.0, beta=0.3)   # delta = 0: no push
    expected = float((u[0] - protos[1, 2]).pow(2).sum())
    assert math.isclose(float(far[0]), expected, rel_tol=1e-5)                    # Eq. (29)
    assert math.isclose(expected, 2 - 2 * float(u[0] @ protos[1, 2]), rel_tol=1e-4)   # unit vectors: 2 - 2 cos


def test_cpp_is_zero_at_the_own_prototype_with_other_classes_beyond_the_margin():
    protos = torch.zeros(3, 1, 3)
    protos[0, 0], protos[1, 0], protos[2, 0] = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0]), torch.tensor([0, 0, 1.0])
    u = torch.tensor([[1.0, 0.0, 0.0]])
    loss, logs = cpp_loss(u, torch.tensor([0]), torch.tensor([0]), protos, delta=0.5, beta=0.3)
    assert abs(float(loss)) < 1e-9 and float(logs["push"]) == 0.0                 # distances sqrt(2) > delta


def test_push_is_a_squared_hinge_on_raw_distance():
    angle = 2 * math.asin(0.15)                                                   # chord length 0.3 < delta = 0.5
    protos = torch.zeros(3, 1, 2, dtype=torch.double)
    protos[0, 0] = torch.tensor([1.0, 0.0])
    protos[1, 0] = torch.tensor([math.cos(angle), math.sin(angle)])
    protos[2, 0] = torch.tensor([-1.0, 0.0])                                      # distance 2: hinge inactive
    u = torch.tensor([[1.0, 0.0]], dtype=torch.double)
    loss, logs = cpp_loss(u, torch.tensor([0]), torch.tensor([0]), protos, delta=0.5, beta=0.3)
    assert math.isclose(float(logs["push"]), (0.5 - 0.3) ** 2, rel_tol=1e-6)      # Eq. (30)
    assert math.isclose(float(loss), 0.0 + 0.3 * 0.04, rel_tol=1e-6)              # Eq. (31), beta = 0.3


def test_push_only_reads_other_classes_at_the_same_scale(gen):
    d = 8
    protos = _unit(9, d, gen).view(3, 3, d)
    u, labels, scales = _unit(6, d, gen), torch.tensor([0, 0, 1, 1, 2, 2]), torch.ones(6, dtype=torch.long)
    base, _ = cpp_loss(u, labels, scales, protos, delta=1.5, beta=0.3)
    other_scales = protos.clone()
    other_scales[:, 0], other_scales[:, 2] = _unit(3, d, gen), _unit(3, d, gen)
    same, _ = cpp_loss(u, labels, scales, other_scales, delta=1.5, beta=0.3)
    assert math.isclose(float(base), float(same), rel_tol=1e-6)                   # other scales are never read
    moved = protos.clone()
    moved[:, 1] = _unit(3, d, gen)
    changed, _ = cpp_loss(u, labels, scales, moved, delta=1.5, beta=0.3)
    assert not math.isclose(float(base), float(changed), rel_tol=1e-4)


def test_cpp_mean_over_real_objects_and_gradients(gen):
    d = 8
    memory = _memory_with(_unit(9, d, gen).view(3, 3, d))
    u = _unit(10, d, gen).requires_grad_(True)
    labels, scales = torch.randint(0, 3, (10,), generator=gen), torch.randint(0, 3, (10,), generator=gen)
    loss, logs = cpp_loss(u, labels, scales, memory.prototypes, delta=1.2, beta=0.3)
    singles = [cpp_loss(u[i:i + 1], labels[i:i + 1], scales[i:i + 1], memory.prototypes, 1.2, 0.3)[0] for i in range(10)]
    assert math.isclose(float(loss), float(torch.stack(singles).mean()), rel_tol=1e-5)    # 1/|O_r| sum
    assert math.isclose(float(loss), float(logs["pull"] + 0.3 * logs["push"]), rel_tol=1e-5)
    loss.backward()
    assert u.grad is not None and u.grad.abs().sum() > 0
    assert not memory.prototypes.requires_grad and len(list(memory.parameters())) == 0    # a buffer, not a parameter
    empty, _ = cpp_loss(torch.zeros(0, d), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long), memory.prototypes)
    assert float(empty) == 0.0


def test_pull_gradient_moves_the_embedding_towards_its_prototype(gen):
    d = 8
    protos = _unit(3, d, gen).view(3, 1, d)
    u = _unit(1, d, gen).requires_grad_(True)
    loss, _ = cpp_loss(u, torch.tensor([1]), torch.tensor([0]), protos, delta=0.0, beta=0.0)
    loss.backward()
    stepped = F.normalize(u.detach() - 0.1 * u.grad, dim=-1)
    assert float(stepped[0] @ protos[1, 0]) > float(u.detach()[0] @ protos[1, 0])
