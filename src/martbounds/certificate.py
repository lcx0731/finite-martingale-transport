"""Direct rational certificate checks, independent of the LP constraint matrix."""

from dataclasses import dataclass
from fractions import Fraction as F

from .model import payoff_matrix


class CertificateError(RuntimeError):
    """A proposed solution did not pass exact validation; no bound is returned."""


@dataclass(frozen=True)
class Certificate:
    direction: str
    price: F
    coupling: tuple[tuple[F, ...], ...]
    initial_static: tuple[F, ...]
    terminal_static: tuple[F, ...]
    delta: tuple[F, ...]

    def to_dict(self):
        return {"direction": self.direction, "price": str(self.price),
                "coupling": [[str(p) for p in row] for row in self.coupling],
                "initial_static": list(map(str, self.initial_static)),
                "terminal_static": list(map(str, self.terminal_static)),
                "delta": list(map(str, self.delta))}


def verify(initial, terminal, payoff, certificate):
    """Raise CertificateError unless feasibility and zero duality gap hold exactly.

    The hedge is u(x) + v(y) + h(x)*(y-x). Upper certificates dominate the
    payoff on every support pair; lower certificates are dominated by it.
    """
    cost = payoff_matrix(initial, terminal, payoff)
    m, n = len(initial.support), len(terminal.support)
    c = certificate
    if c.direction not in ("lower", "upper") or len(c.coupling) != m or any(len(row) != n for row in c.coupling):
        raise CertificateError("invalid certificate direction or coupling shape")
    if (len(c.initial_static), len(c.terminal_static), len(c.delta)) != (m, n, m):
        raise CertificateError("invalid hedge dimensions")
    values = [c.price, *c.initial_static, *c.terminal_static, *c.delta,
              *(value for row in c.coupling for value in row)]
    if any(type(value) not in (F, int) for value in values):
        raise CertificateError("certificate entries must be exact rationals")
    if any(p < 0 for row in c.coupling for p in row):
        raise CertificateError("negative coupling entry")
    for i, (x, mass) in enumerate(zip(initial.support, initial.weights)):
        if sum(c.coupling[i]) != mass:
            raise CertificateError("initial marginal mismatch")
        if sum(p * (y - x) for p, y in zip(c.coupling[i], terminal.support)) != 0:
            raise CertificateError("conditional martingale constraint failed")
    for j, mass in enumerate(terminal.weights):
        if sum(c.coupling[i][j] for i in range(m)) != mass:
            raise CertificateError("terminal marginal mismatch")
    slacks = []
    for i, x in enumerate(initial.support):
        row = []
        for j, y in enumerate(terminal.support):
            hedge = c.initial_static[i] + c.terminal_static[j] + c.delta[i] * (y - x)
            slack = hedge - cost[i][j] if c.direction == "upper" else cost[i][j] - hedge
            if slack < 0:
                raise CertificateError("hedge inequality failed")
            row.append(slack)
        slacks.append(tuple(row))
    primal = sum(c.coupling[i][j] * cost[i][j] for i in range(m) for j in range(n))
    dual = (sum(p * u for p, u in zip(initial.weights, c.initial_static)) +
            sum(p * v for p, v in zip(terminal.weights, c.terminal_static)))
    if primal != c.price or dual != c.price:
        raise CertificateError("primal, dual and stated prices must agree exactly")
    return tuple(slacks)
