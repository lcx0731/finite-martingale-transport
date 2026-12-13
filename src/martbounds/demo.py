"""Synthetic two-date price bounds and exact certificate audits."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import Distribution, InfeasibleMarginals, bound, convex_order, verify
from .reference import two_by_three
from .synthetic import constructed_pair


def _measure(distribution):
    return {"support": list(map(str, distribution.support)), "weights": list(map(str, distribution.weights))}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    initial = Distribution([1, 3], [F(1, 2)] * 2)
    terminal = Distribution([0, 2, 4], [F(1, 3)] * 3)
    strikes = [F(k, 4) for k in range(13)]
    curves, selected = [], None
    for strike in strikes:
        cost = tuple(tuple(max(y - x - strike, F()) for y in terminal.support) for x in initial.support)
        low, high = bound(initial, terminal, cost, "lower"), bound(initial, terminal, cost, "upper")
        reference = two_by_three(initial, terminal, cost)
        assert low.price == reference["lower"] and high.price == reference["upper"]
        independent = sum(p * q * cost[i][j] for i, p in enumerate(initial.weights)
                          for j, q in enumerate(terminal.weights))
        curves.append({"strike": str(strike), "lower": str(low.price), "upper": str(high.price),
                       "independent_coupling": str(independent)})
        if strike == 1:
            assert low.price == 0 and high.price == F(1, 6) and independent == F(1, 3)
            selected = cost, low, high
    cost, low, high = selected
    slacks = verify(initial, terminal, cost, high)
    certificates = {"schema_version": 1, "scope": "Exact finite synthetic marginals; educational use, not investment advice.",
                    "initial": _measure(initial), "terminal": _measure(terminal),
                    "payoff": [[str(v) for v in row] for row in cost],
                    "lower": low.to_dict(), "upper": high.to_dict(),
                    "upper_hedge_slack": [[str(v) for v in row] for row in slacks]}
    (output / "certificates.json").write_text(json.dumps(certificates, indent=2) + "\n")

    rng = random.Random(20261213)
    small_records, large_records = [], []
    for case in range(64):
        a, b, known_plan = constructed_pair(rng)
        c = tuple(tuple(F(rng.randint(-5, 7), rng.randint(1, 4)) for _ in b.support) for _ in a.support)
        oracle = two_by_three(a, b, c)
        lower, upper = bound(a, b, c, "lower"), bound(a, b, c, "upper")
        assert lower.price == oracle["lower"] and upper.price == oracle["upper"]
        known_value = sum(known_plan[i][j] * c[i][j] for i in range(2) for j in range(3))
        assert lower.price <= known_value <= upper.price
        small_records.append({"case": case, "lower": str(lower.price), "upper": str(upper.price),
                              "oracle_matches": True})
    for case in range(16):
        a, b, known_plan = constructed_pair(rng, 4, 5)
        c = tuple(tuple(F(rng.randint(-10, 10)) for _ in b.support) for _ in a.support)
        lower, upper = bound(a, b, c, "lower"), bound(a, b, c, "upper")
        verify(a, b, c, lower)
        verify(a, b, c, upper)
        known_value = sum(known_plan[i][j] * c[i][j] for i in range(4) for j in range(5))
        assert lower.price <= known_value <= upper.price
        large_records.append({"case": case, "lower": str(lower.price), "upper": str(upper.price),
                              "exact_primal_dual_gap": "0"})

    contracted = Distribution([2], [1])
    failure = convex_order(initial, contracted)
    assert not failure.feasible and failure.witness_strike == 2
    try:
        bound(initial, contracted, [[0], [0]])
    except InfeasibleMarginals:
        pass
    else:
        raise AssertionError("infeasible marginals were not rejected")
    order = convex_order(initial, terminal)
    report = {"data": "Deterministic hand-built and seeded rational synthetic marginals and payoffs; no market data.",
              "seed": 20261213, "pricing_curve": curves,
              "convex_order": {"mean_difference": str(order.mean_difference),
                               "call_gaps": [[str(k), str(v)] for k, v in order.call_gaps]},
              "equal_mean_infeasible_case": {"terminal": _measure(contracted),
                  "witness_strike": str(failure.witness_strike),
                  "terminal_minus_initial_call": str(dict(failure.call_gaps)[failure.witness_strike])},
              "independent_coupling_conditional_increments": [str(terminal.mean - x) for x in initial.support],
              "audit": {"two_by_three_cases": len(small_records), "four_by_five_cases": len(large_records),
                        "hand_example_strikes": len(curves),
                        "verified_optimal_certificates": 2 * (len(small_records) + len(large_records) + len(curves)),
                        "small_reference_matches": 2 * len(small_records),
                        "two_by_three": small_records, "four_by_five": large_records}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    axes[0, 0].bar([float(x) - .13 for x in initial.support], list(map(float, initial.weights)),
                   width=.26, color="#266c90", label="Initial X")
    axes[0, 0].bar([float(y) + .13 for y in terminal.support], list(map(float, terminal.weights)),
                   width=.26, color="#2e805e", label="Terminal Y")
    axes[0, 0].set(xticks=range(5), xlabel="Synthetic discounted price", ylabel="Probability",
                   title="Known marginals; both means equal 2", ylim=(0, .65))
    axes[0, 0].legend()
    k = [float(F(r["strike"])) for r in curves]
    lows, highs = [float(F(r["lower"])) for r in curves], [float(F(r["upper"])) for r in curves]
    axes[0, 1].fill_between(k, lows, highs, color="#c2dfd1", label="Sharp martingale interval")
    axes[0, 1].plot(k, lows, color="#2e805e")
    axes[0, 1].plot(k, highs, color="#2e805e")
    axes[0, 1].plot(k, [float(F(r["independent_coupling"])) for r in curves], "--", color="#c16e42",
                    label="Independent coupling (not martingale)")
    axes[0, 1].set(xlabel="Increment threshold K", ylabel="Expected payoff", title="Payoff max(Y - X - K, 0)")
    axes[0, 1].legend(fontsize=8)
    for ax, matrix, title, color, label in [
        (axes[1, 0], high.coupling, "Upper-bound coupling at K = 1", "Blues", "Joint probability"),
        (axes[1, 1], slacks, "Superhedge minus payoff on the grid", "Greens", "Nonnegative hedge slack")]:
        values = np.array(matrix, dtype=float)
        im = ax.imshow(values, cmap=color, vmin=0, aspect="auto")
        ax.set(xticks=range(3), xticklabels=["0", "2", "4"], yticks=range(2), yticklabels=["1", "3"],
               xlabel="Terminal Y", ylabel="Initial X", title=title)
        for i in range(2):
            for j in range(3):
                ax.text(j, i, str(matrix[i][j]), ha="center", va="center",
                        color="white" if values[i, j] > values.max() * .55 else "#17212b", fontsize=13)
        fig.colorbar(im, ax=ax, label=label, shrink=.85)
    fig.suptitle("Finite martingale transport · exact price bounds and support-wise hedges", fontsize=14)
    fig.savefig(output / "martingale-bounds.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"output": str(output), "lower_at_K_1": str(low.price), "upper_at_K_1": str(high.price),
                      "verified_certificates": report["audit"]["verified_optimal_certificates"],
                      "small_reference_matches": report["audit"]["small_reference_matches"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
