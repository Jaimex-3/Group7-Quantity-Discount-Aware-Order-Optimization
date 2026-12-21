"""The worked example from the Final Project Document (Section 4).

D = 1,200 units/year, S = 50 per order, h = 20 % per year.
All-units prices: 10.00 (1-99), 9.50 (100-499), 9.00 (500+).
"""

import pytest

from qdopt import Constraints, CostParameters, PriceSchedule, brute_force, eoq, optimize, total_cost

PARAMS = CostParameters(annual_demand=1200, ordering_cost=50, holding_rate=0.20)
ALL_UNITS = PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "all_units")


def test_eoq_at_middle_tier_is_about_251():
    assert eoq(1200, 50, 0.20, 9.5) == pytest.approx(251.3, abs=0.1)


def test_cost_at_eoq_is_about_11878():
    assert total_cost(251, ALL_UNITS, PARAMS) == pytest.approx(11877.49, abs=0.01)


def test_cost_at_500_is_11370():
    assert total_cost(500, ALL_UNITS, PARAMS) == pytest.approx(11370.0, abs=1e-6)


def test_unconstrained_optimum_jumps_to_the_500_break():
    d = optimize(ALL_UNITS, PARAMS)
    assert d.quantity == 500
    assert d.total_cost == pytest.approx(11370.0)
    assert d.tier_price == 9.0
    assert d.binding_constraints == ()


def test_cost_breakdown_adds_up():
    d = optimize(ALL_UNITS, PARAMS)
    assert d.purchase_cost == pytest.approx(10800.0)
    assert d.ordering_cost == pytest.approx(120.0)
    assert d.holding_cost == pytest.approx(450.0)
    assert d.purchase_cost + d.ordering_cost + d.holding_cost == pytest.approx(d.total_cost)


def test_three_month_shelf_life_gives_251():
    # Q <= D*T = 1200 * 0.25 = 300, so the 500 break is out of reach.
    d = optimize(ALL_UNITS, PARAMS, Constraints(shelf_life_years=0.25))
    assert d.quantity == 251
    assert d.total_cost == pytest.approx(11877.49, abs=0.01)
    assert d.binding_constraints == ("shelf_life",)


def test_capacity_and_budget_block_the_discount_too():
    assert optimize(ALL_UNITS, PARAMS, Constraints(capacity=400)).quantity == 251
    d = optimize(ALL_UNITS, PARAMS, Constraints(budget=4000))  # 500 * 9 = 4500 > 4000
    assert d.quantity == 251
    assert d.binding_constraints == ("budget",)


def test_generous_constraints_change_nothing():
    d = optimize(ALL_UNITS, PARAMS, Constraints(capacity=1000, budget=10_000, shelf_life_years=1.0))
    assert d.quantity == 500
    assert d.binding_constraints == ()


@pytest.mark.parametrize(
    "constraints",
    [None, Constraints(shelf_life_years=0.25), Constraints(capacity=400), Constraints(budget=4000)],
)
def test_matches_brute_force(constraints):
    fast = optimize(ALL_UNITS, PARAMS, constraints)
    slow = brute_force(ALL_UNITS, PARAMS, constraints)
    assert fast.quantity == slow.quantity
    assert fast.total_cost == pytest.approx(slow.total_cost)
