# Finite martingale transport

Knowing the distributions of a discounted asset at two dates does not determine
the value of a payoff depending on both dates. It also does not justify coupling
the dates independently: the joint law must satisfy a **conditional martingale
constraint**.

This project computes sharp lower and upper expected payoffs on a small finite
grid. A numerical optimizer proposes a basis; exact rational arithmetic then
reconstructs an attaining coupling and a matching subhedge or superhedge. A result
is returned only after every constraint and the zero duality gap pass exact checks.

**Educational research software only; not investment advice.** All examples are
deterministic or seeded synthetic models. There are no market observations,
estimated returns, claimed trading performance, or personal research results.

![Synthetic martingale transport bounds](results/martingale-bounds.png)

## Reproduce

Python 3.11 or 3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
martingale-bounds-demo --output results
```

The demo writes `metrics.json`, `certificates.json` and `martingale-bounds.png`.
GitHub Actions runs the tests and the full experiment on both Python versions.
NumPy, SciPy, matplotlib and pytest versions are pinned; pip resolves transitive
dependencies. Exact optimal prices are reproducible. On degenerate problems,
different solver/platform versions may choose different valid couplings and
hedges; rendering can also change figure bytes.

## A complete two-by-three example

Let `P(X=1)=P(X=3)=1/2` and `P(Y=0)=P(Y=2)=P(Y=4)=1/3`. Both means are 2. For the
increment payoff `c(X,Y)=max(Y-X-1,0)`, the exact price interval is **[0, 1/6]**.

```python
from fractions import Fraction as F
from martbounds import Distribution, bound, verify

initial = Distribution([1, 3], [F(1, 2), F(1, 2)])
terminal = Distribution([0, 2, 4], [F(1, 3)] * 3)
payoff = [[0, 0, 2], [0, 0, 0]]
lower = bound(initial, terminal, payoff, direction="lower")
upper = bound(initial, terminal, payoff, direction="upper")
assert lower.price == 0 and upper.price == F(1, 6)
slack = verify(initial, terminal, payoff, upper)
assert all(value >= 0 for row in slack for value in row)
```

All feasible joint laws have the following form, with `0 <= t <= 1/12`:

| | Y=0 | Y=2 | Y=4 |
|---|---:|---:|---:|
| X=1 | 1/4+t | 1/4-2t | t |
| X=3 | 1/12-t | 1/12+2t | 1/3-t |

Only cell `(X=1,Y=4)` pays, with payoff 2. Its expected payoff is `2t`, proving the
interval independently of optimization. The endpoint couplings attain both bounds.

One matching upper hedge is `H(x,y)=u(x)+v(y)+h(x)(y-x)` with:

- `u(1)=-1`, `u(3)=0`;
- `v(0)=2`, `v(2)=v(4)=0`;
- `h(1)=1`, `h(3)=0`.

It dominates the payoff on every support pair. Its expected static cost is
`-1/2 + 2/3 = 1/6`; the dynamic term has expectation zero under every admissible
martingale. The only strictly positive hedge slack is 2 at `(X=3,Y=0)`, a cell
assigned zero mass by the upper attaining coupling. The zero hedge and the
`t=0` coupling establish the lower bound.

The independent coupling has the correct marginals but assigns probability 1/6
to the paying cell, giving expected payoff **1/3**, outside the martingale interval.
It has `E[Y-X | X=1]=1` and `E[Y-X | X=3]=-1`: equality of unconditional means
does not enforce the conditional constraint.

## Feasibility before pricing

For finite one-dimensional laws, a martingale coupling exists exactly when the
initial law is below the terminal law in convex order. The implementation checks:

1. Both distributions have strictly positive weights summing exactly to one.
2. Their means agree exactly.
3. `E[(Y-K)+] - E[(X-K)+] >= 0` at every point in the union of the supports.

Checking these knots suffices: the call-price difference is linear between knots
and zero beyond the extreme knots when masses and means agree. The returned
`ConvexOrder` report contains every exact call gap and a violating strike when
one exists. `bound` rejects infeasible marginals before calling the optimizer.

For example, replacing the terminal law by a point mass at 2 preserves the mean
but violates the call inequality at strike 2: the gap is **-1/2**. The program
reports this witness rather than treating a numerical solver status as proof.

## The primal and dual problems

For initial masses `mu_i`, terminal masses `nu_j` and joint masses `pi_ij`, the
primal maximizes or minimizes `sum(pi_ij*c_ij)` subject to:

```text
pi_ij >= 0
sum_j pi_ij = mu_i
sum_i pi_ij = nu_j
sum_j pi_ij * (y_j - x_i) = 0   for every i
```

For an upper bound, choose static values `u_i`, `v_j` and dynamic holdings `h_i`
such that `u_i + v_j + h_i*(y_j-x_i) >= c_ij` on the entire finite grid. Its cost is
`sum(mu_i*u_i) + sum(nu_j*v_j)`. Reverse the inequality for a lower bound.
If an admissible coupling and such a hedge have exactly the same value, weak
duality proves that value is the sharp optimum. No approximate gap threshold is
used for this conclusion.

`verify` checks the coupling directly, including **every** marginal and conditional
mean, then checks the support-wise hedge inequalities and equality of primal,
dual and stated prices. It does not reuse the solver's constraint matrix or
its residual estimates. Public certificates contain exact `Fraction` entries;
`to_dict()` exports rational strings for inspection in `certificates.json`.
Certification is mathematical relative to the supplied finite inputs, not a
signature or authentication of data provenance.

## How the numerical proposal is used

The equality constraints contain dependencies. Exact elimination first selects
independent rows. SciPy's HiGHS dual simplex proposes an optimum of the reduced
floating-point LP. Columns with positive proposed mass are considered first;
near-zero reduced-cost columns complete a degenerate basis. Two exact rational
linear solves reconstruct the basic coupling and its dual potentials.

The `1e-9` cutoff in this column ordering only guides basis selection. It does not
round input probabilities, relax a constraint, or determine acceptance. The exact
checker validates the reconstructed solution against the full original problem.
If the numerical proposal fails or the reconstruction does not certify, the API
raises `CertificateError` and returns **no purported bound**. It does not silently
repair negative entries or adjust a marginal. A failed proposal does not imply
mathematical infeasibility; only the exact convex-order check establishes that.

This is a certificate-producing solver for small, reasonably scaled examples,
not a complete exact simplex implementation. It tries one selected basis and may
decline a valid but numerically difficult problem. Supports may contain 1–8
strictly increasing points each, so there are at most 64 coupling variables.
Weights must be positive; remove zero masses and aggregate duplicates first.
Inputs accept integers, `Fraction`, and rational/decimal strings, but reject
floats and booleans. Input numerator and denominator sizes are capped at 256 bits,
and absolute values at 1,000,000. Intermediate exact fractions can grow larger;
these limits are not a general runtime guarantee.

## Synthetic validation

The deterministic example is evaluated at 13 increment thresholds from 0 to 3 in
steps of 1/4. The independent two-by-three reference eliminates row mass and row
mean to express all couplings using one parameter; positivity and column masses
give its interval, and the affine objective is optimized at the endpoints. It
does not use LP matrices, Gaussian elimination, or numerical solver output.

With Python random seed `20261213`, the demo also creates:

- 64 two-by-three cases with rational payoffs; both bounds must agree exactly
  with the independent one-parameter reference.
- 16 four-by-five cases with integer payoffs; each returned lower/upper pair must
  have exact primal-dual certificates and contain the value of a known feasible plan.

These marginals are generated from positive rational conditional probabilities:
initial support points are their conditional terminal means, and terminal masses
are obtained by mixing the rows. Thus feasibility is constructed, not assumed
from solver success. Cases with duplicate initial support points are redrawn.
The generated test payoffs can be signed and are not claimed to be traded contracts.
The run checks **186 optimal certificates**, including **128 seeded comparisons**
against the independent small-problem reference. The results are finite synthetic
validation counts, not empirical coverage probabilities or market evidence.

Tests cover hand-computed couplings, terminal-only payoffs, the identified second
moment of the increment, singleton and identical marginals, signed payoff changes,
affine state changes, random reference cases, certificate tampering, deliberately
false numerical-success proposals, infeasibility witnesses and input validation.

## Interpretation and limitations

Prices here are expectations for a discounted asset in an idealized frictionless
two-date model. The example may equivalently be read as using zero rates and no
dividends. Static payoffs on both dates and the dynamic stock position are assumed
available in the finite model. The checker only establishes hedge inequalities
on the declared support grid; it does **not** establish a hedge between grid points
or outside them.

The marginals are known exactly. No calibration to option quotes, bid-ask spreads,
transaction costs, short-selling limits, statistical uncertainty, interpolation
error, continuous-time path restriction, or multi-asset model is included.
Discretizing a continuous law changes the model; these intervals are not automatic
bounds for the undiscretized problem. The existence of several admissible prices
is dependence uncertainty within the specified class, not a confidence interval.

The mathematical formulation belongs to established martingale optimal transport;
see [Beiglböck, Henry-Labordère and Penkner, *Model-independent Bounds for Option
Prices: A Mass Transport Approach*](https://arxiv.org/abs/1106.5929).
The numerical proposal uses [SciPy's HiGHS interface](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html).
This is an original small finite implementation, not a reproduction of an author's
code or a claim of a new theorem. MIT licensed.

Core files are under `src/martbounds`: `model.py` for rational laws/convex order,
`solver.py` and `linear.py` for proposals/reconstruction, `certificate.py` for
independent verification, and `reference.py` for the two-by-three geometry.
`synthetic.py` and `demo.py` define the reproducible experiments.
