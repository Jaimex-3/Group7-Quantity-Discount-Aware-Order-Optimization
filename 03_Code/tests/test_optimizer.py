"""Optimiser behaviour and exhaustive cross-checks against brute force."""

import math
import random

import pytest

from qdopt import (
    Constraints,
    CostParameters,
    InfeasibleOrderError,
    PriceSchedule,
    brute_force,
    eoq,
    is_feasible,
    optimize,
)

PARAMS = CostParameters(annual_demand=1200, ordering_cost=50, holding_rate=0.20)


# --------------------------------------------------------------------------- basics


def test_single_price_reduces_to_classic_eoq():
    s = PriceSchedule([(1, 8.0)])
    d = optimize(s, PARAMS)
    q = eoq(1200, 50, 0.2, 8.0)
    assert d.quantity in (math.floor(q), math.ceil(q))


def test_incremental_optimum_lies_strictly_inside_a_tier():
    s = PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "incremental")
    d = optimize(s, PARAMS)
    # Stationary point of the last tier: sqrt(2*1200*(50+299)/(0.2*9)) ~ 682.1.
    assert d.quantity == 682
    assert d.tier_index == 2
    assert d.quantity not in (100, 500)


def test_incremental_costs_at_least_as_much_as_all_units():
    au = optimize(PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "all_units"), PARAMS)
    inc = optimize(PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "incremental"), PARAMS)
    assert inc.total_cost >= au.total_cost


def test_small_discount_is_not_worth_it():
    # RQ3: a 0.5 % discount at 2,000 units ties up too much stock.
    s = PriceSchedule([(1, 10.0), (2000, 9.95)])
    d = optimize(s, PARAMS)
    assert d.tier_index == 0
    assert d.quantity in (244, 245)


def test_high_holding_rate_makes_large_breaks_unattractive():
    s = PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)])
    cheap_to_hold = optimize(s, CostParameters(1200, 50, 0.15))
    costly_to_hold = optimize(s, CostParameters(1200, 50, 0.60))
    assert cheap_to_hold.quantity == 500
    assert costly_to_hold.quantity < 500


def test_infeasible_budget_raises():
    s = PriceSchedule([(1, 10.0), (100, 9.5)])
    with pytest.raises(InfeasibleOrderError):
        optimize(s, PARAMS, Constraints(budget=5.0))
    with pytest.raises(InfeasibleOrderError):
        brute_force(s, PARAMS, Constraints(budget=5.0))


def test_zero_shelf_life_capacity_raises():
    s = PriceSchedule([(1, 10.0)])
    with pytest.raises(InfeasibleOrderError):
        optimize(s, PARAMS, Constraints(capacity=0))


def test_all_units_budget_can_favour_a_larger_order():
    # 99 units cost 990 but 100 units cost 950: with B = 955 the 100-unit order
    # is feasible while 96..99 units are not.
    s = PriceSchedule([(1, 10.0), (100, 9.5)])
    params = CostParameters(annual_demand=5000, ordering_cost=200, holding_rate=0.25)
    c = Constraints(budget=955)
    assert not is_feasible(99, s, params, c)
    assert is_feasible(100, s, params, c)
    assert optimize(s, params, c).quantity == brute_force(s, params, c).quantity == 100


def test_recommendation_always_satisfies_constraints():
    s = PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)])
    c = Constraints(capacity=450, budget=3500, shelf_life_years=0.3)
    d = optimize(s, PARAMS, c)
    assert is_feasible(d.quantity, s, PARAMS, c)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        CostParameters(0, 50, 0.2)
    with pytest.raises(ValueError):
        CostParameters(1200, -1, 0.2)
    with pytest.raises(ValueError):
        CostParameters(1200, 50, 0)


# --------------------------------------------------------------------------- brute-force verification


def _random_case(rng: random.Random):
    """A random but realistic instance (ranges follow the project's data plan:
    2-4 tiers, 2-20 % discounts, h in 15-35 %)."""
    n_tiers = rng.randint(2, 4)
    base = round(rng.uniform(2, 50), 2)
    min_qtys = sorted(rng.sample(range(10, 1500), n_tiers - 1))
    total_disc = rng.uniform(0.02, 0.20)
    steps = sorted(rng.uniform(0, total_disc) for _ in range(n_tiers - 2)) + [total_disc]
    pairs = [(1, base)] + [(q, round(base * (1 - d), 4)) for q, d in zip(min_qtys, steps)]
    kind = rng.choice(["all_units", "incremental"])
    params = CostParameters(
        annual_demand=rng.uniform(100, 20_000),
        ordering_cost=rng.uniform(10, 400),
        holding_rate=rng.uniform(0.15, 0.35),
    )
    constraints = Constraints(
        capacity=rng.choice([None, rng.randint(20, 2000)]),
        budget=rng.choice([None, rng.uniform(base * 20, base * 2000)]),
        shelf_life_years=rng.choice([None, rng.uniform(0.02, 0.5)]),
    )
    return PriceSchedule(pairs, kind), params, constraints


@pytest.mark.parametrize("seed", range(300))
def test_optimizer_matches_brute_force_on_random_instances(seed):
    schedule, params, constraints = _random_case(random.Random(seed))
    try:
        slow = brute_force(schedule, params, constraints)
    except InfeasibleOrderError:
        with pytest.raises(InfeasibleOrderError):
            optimize(schedule, params, constraints)
        return
    fast = optimize(schedule, params, constraints)
    assert fast.total_cost == pytest.approx(slow.total_cost, rel=1e-9)
    assert is_feasible(fast.quantity, schedule, params, constraints)
