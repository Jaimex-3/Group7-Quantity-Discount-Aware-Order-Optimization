"""PuLP (MILP) cross-check of optimize(): worked example and 50 random cases."""

import math
import random

import pytest

pytest.importorskip("pulp")

from qdopt import Constraints, CostParameters, InfeasibleOrderError, PriceSchedule, eoq, optimize  # noqa: E402
from qdopt.milp import solve_milp  # noqa: E402

PARAMS = CostParameters(annual_demand=1200, ordering_cost=50, holding_rate=0.20)
WORKED = [(1, 10.0), (100, 9.5), (500, 9.0)]


@pytest.mark.parametrize(
    "kind, constraints, q_expected, tc_expected",
    [
        ("all_units", None, 500, 11370.00),
        ("all_units", Constraints(shelf_life_years=0.25), 251, 11877.49),
        ("all_units", Constraints(budget=4000), 251, 11877.49),
        ("incremental", None, 682, 12057.78),
    ],
)
def test_worked_example(kind, constraints, q_expected, tc_expected):
    s = PriceSchedule(WORKED, kind)
    m = solve_milp(s, PARAMS, constraints)
    d = optimize(s, PARAMS, constraints)
    assert m.quantity == d.quantity == q_expected
    assert m.total_cost == pytest.approx(tc_expected, abs=0.01)
    assert m.total_cost == pytest.approx(d.total_cost, rel=1e-9)


def _random_case(rng: random.Random):
    D = rng.uniform(100, 5000)
    S = rng.uniform(10, 200)
    h = rng.uniform(0.10, 0.40)
    base = round(rng.uniform(2, 50), 2)
    q_eoq = eoq(D, S, h, base)
    n = rng.randint(1, 3)
    qs = sorted({max(2, int(q_eoq * rng.uniform(0.3, 5.0))) for _ in range(n)})
    depth = rng.uniform(0.02, 0.25)
    pairs = [(1, base)] + [(q, round(base * (1 - depth * (k + 1) / len(qs)), 4)) for k, q in enumerate(qs)]
    kind = rng.choice(["all_units", "incremental"])
    cons = Constraints(
        capacity=int(q_eoq * rng.uniform(0.5, 4)) if rng.random() < 0.5 else None,
        budget=base * q_eoq * rng.uniform(0.5, 4) if rng.random() < 0.5 else None,
        shelf_life_years=rng.uniform(0.02, 0.5) if rng.random() < 0.5 else None,
    )
    return PriceSchedule(pairs, kind), CostParameters(D, S, h), cons


@pytest.mark.parametrize("case", range(50))
def test_random_cases_match_optimize(case):
    rng = random.Random(4400 + case)
    s, params, cons = _random_case(rng)
    try:
        d = optimize(s, params, cons)
    except InfeasibleOrderError:
        with pytest.raises(InfeasibleOrderError):
            solve_milp(s, params, cons)
        return
    m = solve_milp(s, params, cons)
    assert m.total_cost == pytest.approx(d.total_cost, rel=1e-9, abs=1e-6)
    # equal cost means the same quantity unless two quantities tie exactly
    if m.quantity != d.quantity:
        assert math.isclose(m.total_cost, d.total_cost, rel_tol=1e-12)


def test_infeasible_raises():
    s = PriceSchedule(WORKED)
    with pytest.raises(InfeasibleOrderError):
        solve_milp(s, PARAMS, Constraints(budget=5.0))
