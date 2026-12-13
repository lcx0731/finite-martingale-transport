from dataclasses import replace
from fractions import Fraction as F
import random
from types import SimpleNamespace

import numpy as np
import pytest

from martbounds import Distribution, CertificateError, InfeasibleMarginals, bound, convex_order, verify
from martbounds.reference import two_by_three
from martbounds.synthetic import constructed_pair
import martbounds.solver as solver


def example():
    initial = Distribution([1, 3], [F(1, 2)] * 2)
    terminal = Distribution([0, 2, 4], [F(1, 3)] * 3)
    cost = ((0, 0, 2), (0, 0, 0))
    return initial, terminal, cost


def test_hand_computed_sharp_bounds_and_parametric_endpoints():
    a, b, cost = example()
    reference = two_by_three(a, b, cost)
    assert reference['parameter_interval'] == (0, F(1, 12))
    lower, upper = bound(a, b, cost, 'lower'), bound(a, b, cost, 'upper')
    assert lower.price == 0 and upper.price == F(1, 6)
    assert lower.coupling == ((F(1, 4), F(1, 4), F()), (F(1, 12), F(1, 12), F(1, 3)))
    assert upper.coupling == ((F(1, 3), F(1, 12), F(1, 12)), (F(), F(1, 4), F(1, 4)))
    for certificate in (lower, upper):
        slack = verify(a, b, cost, certificate)
        assert all(p * s == 0 for prow, srow in zip(certificate.coupling, slack) for p, s in zip(prow, srow))


def test_identified_terminal_payoff_and_quadratic_increment():
    a, b, _ = example()
    terminal_cost = tuple(tuple(y * y for y in b.support) for _ in a.support)
    increments = tuple(tuple((y - x)**2 for y in b.support) for x in a.support)
    for cost, expected in [(terminal_cost, F(20, 3)), (increments, F(5, 3))]:
        assert bound(a, b, cost, 'lower').price == expected
        assert bound(a, b, cost, 'upper').price == expected


def test_independent_coupling_matches_marginals_but_is_not_a_martingale():
    a, b, cost = example()
    independent = tuple(tuple(p * q for q in b.weights) for p in a.weights)
    value = sum(independent[i][j] * cost[i][j] for i in range(2) for j in range(3))
    upper = bound(a, b, cost)
    assert value == F(1, 3) > upper.price
    with pytest.raises(CertificateError, match='martingale'):
        verify(a, b, cost, replace(upper, coupling=independent, price=value))


def test_equal_means_do_not_imply_convex_order_and_lp_is_not_called(monkeypatch):
    a = Distribution([1, 3], [F(1, 2)] * 2)
    b = Distribution([2], [1])
    report = convex_order(a, b)
    assert report.mean_difference == 0 and not report.feasible
    assert report.witness_strike == 2
    assert dict(report.call_gaps)[F(2)] == -F(1, 2)

    def should_not_run(*args, **kwargs):
        raise AssertionError('infeasible marginals must be rejected before optimization')

    monkeypatch.setattr(solver, 'linprog', should_not_run)
    with pytest.raises(InfeasibleMarginals) as error:
        bound(a, b, [[0], [0]])
    assert error.value.report == report


def test_mean_mismatch_diagnostic():
    a, _, _ = example()
    b = Distribution([3], [1])
    with pytest.raises(InfeasibleMarginals, match='unequal means'):
        bound(a, b, [[0], [0]])


def test_singletons_and_identical_marginals():
    a = Distribution([2], [1])
    assert bound(a, a, [[7]], 'lower').price == 7
    b = Distribution([0, 2, 4], [F(1, 3)] * 3)
    assert bound(a, b, [[1, 2, 3]]).coupling == (b.weights,)
    c = Distribution([0, 1, 4], [F(1, 4), F(1, 2), F(1, 4)])
    result = bound(c, c, [[3, 7, 2], [1, 4, -2], [5, -8, 6]])
    assert result.coupling == ((F(1, 4), F(), F()), (F(), F(1, 2), F()), (F(), F(), F(1, 4)))
    assert result.price == F(17, 4)


def test_random_two_by_three_bounds_against_independent_interval_geometry():
    rng = random.Random(651)
    for _ in range(24):
        a, b, _ = constructed_pair(rng)
        cost = tuple(tuple(F(rng.randint(-5, 7), rng.randint(1, 4)) for _ in b.support) for _ in a.support)
        oracle = two_by_three(a, b, cost)
        for direction in ('lower', 'upper'):
            assert bound(a, b, cost, direction).price == oracle[direction]


def test_larger_seeded_problems_have_exact_primal_dual_certificates():
    rng = random.Random(235)
    for _ in range(8):
        a, b, _ = constructed_pair(rng, 4, 5)
        assert convex_order(a, b).feasible
        cost = tuple(tuple(F(rng.randint(-10, 10)) for _ in b.support) for _ in a.support)
        low, high = bound(a, b, cost, 'lower'), bound(a, b, cost, 'upper')
        verify(a, b, cost, low)
        verify(a, b, cost, high)
        assert low.price <= high.price


def test_payoff_sign_and_affine_state_changes():
    a, b, cost = example()
    high = bound(a, b, cost).price
    negative = tuple(tuple(-v for v in row) for row in cost)
    assert bound(a, b, negative, 'lower').price == -high
    shifted_a = Distribution(tuple(10 + 3 * x for x in a.support), a.weights)
    shifted_b = Distribution(tuple(10 + 3 * x for x in b.support), b.weights)
    assert bound(shifted_a, shifted_b, cost).price == high


def test_tampered_certificates_are_rejected():
    a, b, cost = example()
    c = bound(a, b, cost)
    candidates = [replace(c, price=c.price + 1), replace(c, direction='approximate'),
                  replace(c, initial_static=(c.initial_static[0] + 1, c.initial_static[1])),
                  replace(c, delta=(0.0, 0.0)), replace(c, terminal_static=(F(),)),
                  replace(c, coupling=((F(-1), F(1), F(1)), c.coupling[1]))]
    for bad in candidates:
        with pytest.raises(CertificateError):
            verify(a, b, cost, bad)


def test_successful_solver_status_is_not_accepted_without_exact_certificate(monkeypatch):
    a, b, cost = example()
    fake = SimpleNamespace(success=True, x=np.zeros(6), lower=SimpleNamespace(marginals=np.zeros(6)))
    monkeypatch.setattr(solver, 'linprog', lambda *args, **kwargs: fake)
    with pytest.raises(CertificateError):
        bound(a, b, cost)


def test_solver_failure_is_distinct_from_proven_infeasibility(monkeypatch):
    a, b, cost = example()
    fake = SimpleNamespace(success=False, message='synthetic numerical failure')
    monkeypatch.setattr(solver, 'linprog', lambda *args, **kwargs: fake)
    with pytest.raises(CertificateError, match='proposal failed'):
        bound(a, b, cost)


@pytest.mark.parametrize('support,weights', [([], []), ([1, 1], ['1/2', '1/2']),
    ([2, 1], ['1/2', '1/2']), ([0, 1], [0, 1]), ([0, 1], ['1/3', '1/3']),
    ([1.0], [1]), ([True], [1]), ([0], ['1/0']), ([0], [F(1, 2**300)]),
    (list(range(9)), [F(1, 9)] * 9), ([1_000_001], [1])])
def test_invalid_distributions(support, weights):
    with pytest.raises(ValueError):
        Distribution(support, weights)


@pytest.mark.parametrize('cost', [[[0]], [[0, 0, 0]], [[0, 0, 0], [0, 0, 0.5]],
                                [[0, 0, 0], [0, 0, 1_000_001]]])
def test_invalid_payoffs(cost):
    a, b, _ = example()
    with pytest.raises(ValueError):
        bound(a, b, cost)
