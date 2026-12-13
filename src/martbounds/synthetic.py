"""Seeded rational examples constructed from known martingale transitions."""

from fractions import Fraction as F

from .model import Distribution


def constructed_pair(rng, initial_size=2, terminal_size=3):
    """Return two marginals and a known feasible plan; no real market data."""
    if type(initial_size) is not int or type(terminal_size) is not int or not 1 <= initial_size <= 8 or not 2 <= terminal_size <= 8:
        raise ValueError("synthetic generator needs 1..8 initial and 2..8 terminal points")
    y = tuple(F(2 * j) for j in range(terminal_size))
    while True:
        raw = [rng.randint(1, 9) for _ in range(initial_size)]
        p = [F(value, sum(raw)) for value in raw]
        transitions = []
        for _ in range(initial_size):
            weights = [rng.randint(1, 9) for _ in y]
            transitions.append(tuple(F(v, sum(weights)) for v in weights))
        x = [sum(q * point for q, point in zip(row, y)) for row in transitions]
        if len(set(x)) == initial_size:
            break
    order = sorted(range(initial_size), key=lambda i: x[i])
    plan = tuple(tuple(p[i] * q for q in transitions[i]) for i in order)
    initial = Distribution(tuple(x[i] for i in order), tuple(p[i] for i in order))
    terminal = Distribution(y, tuple(sum(row[j] for row in plan) for j in range(terminal_size)))
    return initial, terminal, plan
