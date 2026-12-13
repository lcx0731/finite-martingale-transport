"""Exact finite probability measures and convex-order diagnostics."""

from dataclasses import dataclass
from fractions import Fraction as F


def rational(value):
    if type(value) not in (int, str, F):
        raise ValueError("use integers, Fraction values, or rational/decimal strings; not floats")
    if isinstance(value, str) and len(value) > 180:
        raise ValueError("rational string is too long")
    try:
        result = F(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("invalid rational value") from error
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 256 or abs(result) > 1_000_000:
        raise ValueError("input rational exceeds the magnitude or 256-bit limit")
    return result


@dataclass(frozen=True)
class Distribution:
    support: tuple
    weights: tuple

    def __post_init__(self):
        support, weights = tuple(map(rational, self.support)), tuple(map(rational, self.weights))
        if not 1 <= len(support) <= 8 or len(support) != len(weights):
            raise ValueError("a distribution needs 1..8 support points and matching weights")
        if any(a >= b for a, b in zip(support, support[1:])):
            raise ValueError("support must be strictly increasing; aggregate duplicates first")
        if any(p <= 0 for p in weights) or sum(weights) != 1:
            raise ValueError("weights must be positive and sum exactly to one")
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "weights", weights)

    @property
    def mean(self):
        return sum((x * p for x, p in zip(self.support, self.weights)), F())

    def call(self, strike):
        strike = rational(strike)
        return sum((max(x - strike, F()) * p for x, p in zip(self.support, self.weights)), F())


@dataclass(frozen=True)
class ConvexOrder:
    mean_difference: F
    call_gaps: tuple[tuple[F, F], ...]

    @property
    def witness_strike(self):
        negative = [(strike, gap) for strike, gap in self.call_gaps if gap < 0]
        return min(negative, key=lambda pair: (pair[1], pair[0]))[0] if negative else None

    @property
    def feasible(self):
        return self.mean_difference == 0 and self.witness_strike is None


def convex_order(initial: Distribution, terminal: Distribution) -> ConvexOrder:
    strikes = sorted(set(initial.support) | set(terminal.support))
    return ConvexOrder(terminal.mean - initial.mean,
                       tuple((k, terminal.call(k) - initial.call(k)) for k in strikes))


def payoff_matrix(initial, terminal, payoff):
    rows = tuple(tuple(map(rational, row)) for row in payoff)
    if len(rows) != len(initial.support) or any(len(row) != len(terminal.support) for row in rows):
        raise ValueError("payoff shape must match initial x terminal support")
    return rows
