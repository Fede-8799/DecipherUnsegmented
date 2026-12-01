"""Independent synthetic oracles for the MIT 2019 integration."""

from itertools import permutations
import math
import random

import numpy as np
import pytest
import torch

from mit2019.flow import (
    distance_matrix, flow_round, lexical_costs, solve_global_flow, uniform_flow, update_flow,
)
from mit2019.inventory import UniversalInventory
from mit2019.objective import NormControlledResidual, flow_objective, lexical_terms, syllabic_penalty
from syllabic_alignment import expected_positions


def test_flow_likelihood_value_and_gradient():
    probabilities = torch.tensor([[0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    logs = probabilities.log().requires_grad_()
    flow = torch.tensor([[0.6, 0.1], [0.2, 0.4]], dtype=torch.float64)
    expected_nll = -(0.8 * math.log(0.5 + 9e-9) + 0.5 * math.log(0.38 + 11e-9)) / 1.3
    reg = torch.tensor(0.26, dtype=logs.dtype, requires_grad=True)
    total, nll, alignment = flow_objective(logs, flow, reg)
    assert nll.item() == pytest.approx(expected_nll)
    assert alignment.item() == pytest.approx(0.2)
    assert total.item() == pytest.approx(expected_nll + 0.1)
    total.backward()
    mix = probabilities * (flow + 1e-8)
    expected_gradient = -mix / mix.sum(dim=0) * flow.sum(dim=0) / 1.3
    torch.testing.assert_close(logs.grad, expected_gradient)
    assert reg.grad.item() == pytest.approx(0.5 / 1.3)


def test_structural_zeros_and_stability():
    log_probs = torch.tensor([[0., float("-inf")], [-1000., float("-inf")]], requires_grad=True)
    total, _, _ = flow_objective(log_probs, torch.tensor([[0., 0.], [1., 0.]]),
                                log_probs.new_zeros(()))
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(log_probs.grad).all()
    assert torch.equal(log_probs.grad[:, 1], torch.zeros(2))
    with pytest.raises(ValueError, match="no flow mass"):
        flow_objective(log_probs, torch.zeros_like(log_probs), log_probs.new_zeros(()))
    with pytest.raises(ValueError, match="unreachable"):
        flow_objective(log_probs, torch.ones_like(log_probs), log_probs.new_zeros(()))


def test_norm_control_trip_cases_and_gradient():
    local = torch.tensor([[3., 4.], [0., 0.], [3., 4.], [3., 4.]], dtype=torch.float64, requires_grad=True)
    context = torch.tensor([[0., 10.], [4., 5.], [0.1, 0.2], [0., 0.]], dtype=torch.float64,
                           requires_grad=True)
    module = NormControlledResidual()
    output = module(local, context)
    expected = torch.tensor([[3., 5.], [0., 0.], [3.1, 4.2], [3., 4.]], dtype=local.dtype)
    torch.testing.assert_close(output, expected)
    assert ((output - local).norm(dim=-1) <= 0.2 * local.norm(dim=-1)).all()
    output.sum().backward()
    assert torch.isfinite(local.grad).all() and torch.isfinite(context.grad).all()
    assert torch.autograd.gradcheck(module, (local[:1].detach().requires_grad_(),
                                             context[:1].detach().requires_grad_()))


def test_shared_inventory_preserves_ipa_and_shares_gradients():
    layer = UniversalInventory(2, 3, 2, 3).double()
    ipa = torch.tensor([[1., 0.], [1., 2.]], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        layer.free_basis.copy_(torch.tensor([[0., 3.]], dtype=torch.float64))
        layer.lost_weights.copy_(torch.tensor([[1., 0., 0.], [0., 1., 0.], [1., 0., 2.]], dtype=torch.float64))
    known, lost = layer(ipa)
    assert torch.equal(known, ipa)
    torch.testing.assert_close(lost, torch.tensor([[1., 0.], [1., 2.], [1., 6.]], dtype=torch.float64))
    (known @ lost.T).sum().backward()
    assert ipa.grad.abs().sum() > 0
    assert layer.free_basis.grad.abs().sum() > 0
    assert layer.lost_weights.grad.abs().sum() > 0


def test_lag2_syllabic_pairs_mask_and_boundaries():
    positions = torch.tensor([[[0., 0., 1., 1., 2., 2.]],
                              [[0., 1., 2., 3., 4., 5.]],
                              [[0., 0.2, 1.3, 999., 999., 999.]]], requires_grad=True)
    known_lengths = torch.tensor([6, 6, 3])
    lost_lengths = torch.tensor([7])
    lag2 = syllabic_penalty(positions, known_lengths, lost_lengths, "lag2")
    torch.testing.assert_close(lag2.flatten(), torch.tensor([0., 4., 0.09]))
    lag2.sum().backward()
    assert (positions.grad[2, 0, 3:] == 0).all()
    assert positions.grad[2, 0, 2] != 0
    lag1 = syllabic_penalty(positions.detach(), known_lengths, lost_lengths, "lag1")
    assert lag1[0].item() == 3.0 and lag1[1].item() == 0.0
    assert syllabic_penalty(positions[:1], torch.tensor([2]), lost_lengths, "lag2").item() == 0
    # The released Lag1 alignment saturates at the lost end.
    ended = torch.tensor([[[0., 1., 2., 2., 2., 2.]]])
    assert syllabic_penalty(ended, torch.tensor([6]), torch.tensor([3]), "lag1").item() == 0


def test_soft_position_posterior_masks_padded_glyphs():
    costs = torch.tensor([[[1., 2., -50.], [1., 2., -50.], [2., 1., -50.]]], requires_grad=True)
    glyphs = torch.tensor([[0, 1, 2]])
    positions = expected_positions(costs, glyphs, torch.tensor([2]))
    torch.testing.assert_close(positions[0, 0, 0], torch.tensor(1 / (1 + math.e)))
    torch.testing.assert_close(positions[0, 0, 2], torch.tensor(math.e / (1 + math.e)))
    terms = lexical_terms(torch.zeros((1, 1)), syllabic_penalty(
        positions, torch.tensor([3]), torch.tensor([2]), "lag2").T)
    terms.source_penalties.sum().backward()
    assert (costs.grad[..., 2] == 0).all()
    assert torch.isfinite(costs.grad).all() and costs.grad.abs().sum() > 0


def test_exact_edit_expectation_includes_tail_and_zero_self_distance():
    forms = [("kʰ", "ɑ"), ("kʰ",), ("t", "i")]
    distances = distance_matrix(forms)
    np.testing.assert_array_equal(distances, [[0, 0.5, 2 / 3], [0.5, 0, 1], [2 / 3, 1, 0]])
    logs = np.log([[0.7, 0.2, 0.1]])
    values = lexical_costs(logs, distances)
    np.testing.assert_allclose(values, [[0.2 * 0.5 + 0.1 * 2 / 3, 0.7 * 0.5 + 0.1,
                                         0.7 * 2 / 3 + 0.2]])
    np.testing.assert_array_equal(lexical_costs(logs), -logs)


def test_global_solver_against_enumeration_and_full_graph_fallback():
    costs = np.array([[0.01, 0.42, 0.90], [0.41, 0.68, 0.49], [0.0, 0.73, 0.33]])
    flow, _ = solve_global_flow(costs, 3, random.Random(0))
    optimum = min(sum(int(costs[i, j] * 100) for i, j in enumerate(p))
                  for p in permutations(range(3)))
    assert np.trunc(costs[flow > 0] * 100).sum() == optimum
    restricted = np.array([[0., np.inf, np.inf, np.inf],
                           [0., np.inf, np.inf, 1.],
                           [np.inf, 0., 1., np.inf]])
    flow, info = solve_global_flow(restricted, 3, random.Random(1), top_k=1)
    assert info["full_graph_fallback"] and flow[1, 3] == 1
    with pytest.raises(RuntimeError, match="No feasible matching"):
        solve_global_flow(restricted[:, :3], 3, random.Random(1), top_k=1)


def test_uniform_warmup_and_progressive_demand():
    flow = uniform_flow(4, 3, 3)
    np.testing.assert_array_equal(flow, np.full((4, 3), 0.25))
    assert [flow_round(i, 1, 3, 2) for i in (1, 2, 3, 4)] == [(1, False), (2, True), (3, True), (3, True)]
    hard = np.zeros_like(flow)
    hard[2, 1] = 1
    mixed = update_flow(flow, hard)
    assert mixed[2, 1] == pytest.approx(0.325)
    assert mixed.sum() == pytest.approx(2.8)
