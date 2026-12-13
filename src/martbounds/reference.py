"""Independent one-parameter geometry for a two-by-three transport problem."""

from fractions import Fraction as F


def two_by_three(initial, terminal, payoff):
    if len(initial.support) != 2 or len(terminal.support) != 3:
        raise ValueError("reference is only for two initial and three terminal points")
    if initial.mean != terminal.mean:
        raise ValueError("unequal means")
    x, p = initial.support[0], initial.weights[0]
    y0, y1, y2 = terminal.support
    # t is the first row's mass at y2. Row mass and mean determine the other two.
    a1, b1 = (x - y0) * p / (y1 - y0), -(y2 - y0) / (y1 - y0)
    offsets, slopes = (p - a1, a1, F()), (-1 - b1, b1, F(1))
    low, high = F(), terminal.weights[2]
    for offset, slope, mass in zip(offsets, slopes, terminal.weights):
        if not slope:
            if not 0 <= offset <= mass:
                raise ValueError("empty transport interval")
        else:
            ends = sorted((-offset / slope, (mass - offset) / slope))
            low, high = max(low, ends[0]), min(high, ends[1])
    if low > high:
        raise ValueError("empty transport interval")

    def endpoint(t):
        first = tuple(a + b * t for a, b in zip(offsets, slopes))
        second = tuple(p - q for p, q in zip(terminal.weights, first))
        value = sum(first[j] * payoff[0][j] + second[j] * payoff[1][j] for j in range(3))
        return value, (first, second)

    left, right = endpoint(low), endpoint(high)
    return {"parameter_interval": (low, high), "lower": min(left[0], right[0]),
            "upper": max(left[0], right[0]), "endpoints": (left[1], right[1])}
