"""Numerical basis proposals followed by exact primal-dual reconstruction."""

from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

from .certificate import Certificate, CertificateError, verify
from .linear import independent_indices, solve_square
from .model import convex_order, payoff_matrix


class InfeasibleMarginals(ValueError):
    def __init__(self, report):
        self.report = report
        message = (f"unequal means: terminal minus initial = {report.mean_difference}"
                   if report.mean_difference else f"convex order fails at strike {report.witness_strike}")
        super().__init__(message)


def _constraints(initial, terminal):
    m, n = len(initial.support), len(terminal.support)
    rows, rhs = [], []
    for i in range(m):
        rows.append([F(k // n == i) for k in range(m * n)])
        rhs.append(initial.weights[i])
    for j in range(n):
        rows.append([F(k % n == j) for k in range(m * n)])
        rhs.append(terminal.weights[j])
    for i, x in enumerate(initial.support):
        rows.append([terminal.support[k % n] - x if k // n == i else F() for k in range(m * n)])
        rhs.append(F())
    return rows, rhs


def bound(initial, terminal, payoff, direction="upper"):
    if direction not in ("lower", "upper"):
        raise ValueError("direction must be 'lower' or 'upper'")
    cost = payoff_matrix(initial, terminal, payoff)
    report = convex_order(initial, terminal)
    if not report.feasible:
        raise InfeasibleMarginals(report)
    m, n = len(initial.support), len(terminal.support)
    full_a, full_b = _constraints(initial, terminal)
    kept = independent_indices(full_a)
    a, b = [full_a[i] for i in kept], [full_b[i] for i in kept]
    sign = 1 if direction == "lower" else -1
    objective = [sign * value for row in cost for value in row]
    proposal = linprog(np.array(objective, dtype=float), A_eq=np.array(a, dtype=float),
                       b_eq=np.array(b, dtype=float), bounds=(0, None), method="highs-ds")
    if not proposal.success:
        raise CertificateError(f"numerical basis proposal failed: {proposal.message}")
    if (np.shape(proposal.x) != (m * n,) or np.shape(proposal.lower.marginals) != (m * n,) or
            not np.isfinite(proposal.x).all() or not np.isfinite(proposal.lower.marginals).all()):
        raise CertificateError("invalid numerical proposal arrays")
    # Positive columns first; complete a degenerate basis with near-tight columns.
    # This tolerance only orders proposals. Exact verification decides acceptance.
    order = sorted(range(m * n), key=lambda j: (
        0 if proposal.x[j] > 1e-9 else 1,
        -proposal.x[j] if proposal.x[j] > 1e-9 else abs(proposal.lower.marginals[j]), j))
    independent = independent_indices([[row[j] for row in a] for j in order])
    basis = [order[index] for index in independent]
    if len(basis) != len(a):
        raise CertificateError("could not form a full-rank exact basis")
    square = [[row[j] for j in basis] for row in a]
    masses = solve_square(square, b)
    dual = solve_square(list(map(list, zip(*square))), [objective[j] for j in basis])
    flat = [F()] * (m * n)
    for j, mass in zip(basis, masses):
        flat[j] = mass
    potentials = [F()] * len(full_a)
    for index, value in zip(kept, dual):
        potentials[index] = sign * value
    price = sum(p * value for p, value in zip(flat, [v for row in cost for v in row]))
    result = Certificate(direction, price,
        tuple(tuple(flat[i * n:(i + 1) * n]) for i in range(m)),
        tuple(potentials[:m]), tuple(potentials[m:m + n]), tuple(potentials[m + n:]))
    verify(initial, terminal, cost, result)
    return result
