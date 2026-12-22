"""Simulation, demand generator and experiment sanity checks."""

import math

import numpy as np
import pytest

from qdopt.demand import DemandProfile, generate_demand
from qdopt.experiment import paired_savings, policy_summary, run_experiment
from qdopt.scenarios import Scenario, random_scenario
from qdopt.schedule import PriceSchedule
from qdopt.simulation import POLICIES, make_plan, run_scenario, simulate


def _flat_scenario(**kw) -> Scenario:
    base = dict(
        scenario_id=0,
        seed=1,
        profile=DemandProfile(mean_daily=10, cv=0, weekly_amplitude=0, yearly_amplitude=0),
        schedule=PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "all_units"),
        ordering_cost=50,
        holding_rate=0.2,
        lead_time_days=5,
        lost_sale_penalty=5.0,
        capacity=None,
        budget=None,
        shelf_life_days=None,
    )
    base.update(kw)
    return Scenario(**base)


# --------------------------------------------------------------------------- demand


def test_demand_is_reproducible_and_non_negative():
    p = DemandProfile(mean_daily=12, cv=0.5)
    a = generate_demand(p, 365, np.random.default_rng(3))
    b = generate_demand(p, 365, np.random.default_rng(3))
    assert (a == b).all()
    assert a.min() >= 0
    assert a.mean() == pytest.approx(12, rel=0.15)


def test_intermittent_demand_has_many_zero_days():
    p = DemandProfile(mean_daily=2, cv=0.4, zero_day_prob=0.7)
    d = generate_demand(p, 2000, np.random.default_rng(0))
    assert (d == 0).mean() == pytest.approx(0.7, abs=0.05)
    assert d.mean() == pytest.approx(2, rel=0.15)
    assert p.is_intermittent


# --------------------------------------------------------------------------- simulation


def test_deterministic_demand_gives_expected_orders():
    sc = _flat_scenario()
    demand = np.full(365, 10)
    plan = make_plan(sc, np.full(365, 10))
    assert plan.order_qty["B"] == 427  # EOQ at 10.00 with D = 3650
    assert plan.order_qty["C"] == 500  # the 500 break pays off
    res = {p: simulate(sc, p, plan, demand) for p in POLICIES}
    for r in res.values():
        # No safety stock: at most one day's demand is lost per order (the
        # position can undershoot ROP by less than one day's demand).
        assert r.lost_units <= 10 * r.orders
        assert r.expired_units == 0
    # ~ (3650 - opening stock) / Q orders
    assert res["B"].orders == pytest.approx((3650 - 200) / 427, abs=1.5)
    assert res["C"].orders == pytest.approx((3650 - 200) / 500, abs=1.5)
    assert res["C"].discount_captured > res["B"].discount_captured


def test_cost_components_add_up_and_same_demand_for_all_policies():
    sc = random_scenario(7, 12345)
    _, results = run_scenario(sc)
    assert len({r.demand_units for r in results}) == 1
    for r in results:
        assert r.total_cost == pytest.approx(r.goods_cost + r.ordering_cost + r.holding_cost + r.penalty_cost)
        assert r.ordering_cost == pytest.approx(r.orders * sc.ordering_cost)
        assert 0 <= r.stockout_rate <= 1


def test_policy_d_never_breaks_its_constraints():
    for i in range(40):
        sc = random_scenario(i, 900 + i)
        _, results = run_scenario(sc)
        d = next(r for r in results if r.policy == "D")
        assert d.orders_violating == 0


def test_short_shelf_life_causes_waste_for_c_but_not_d():
    sc = _flat_scenario(shelf_life_days=30)  # 30 days * 10/day = 300 units max
    demand = np.full(365, 10)
    plan = make_plan(sc, np.full(365, 10))
    c = simulate(sc, "C", plan, demand)
    d = simulate(sc, "D", plan, demand)
    assert plan.order_qty["D"] <= 300
    assert c.expired_units > 0
    assert d.expired_units == 0
    assert d.total_cost < c.total_cost


def test_no_shelf_life_means_no_expiry():
    sc = _flat_scenario()
    _, results = run_scenario(sc)
    assert all(r.expired_units == 0 for r in results)


# --------------------------------------------------------------------------- experiment


def test_small_experiment_tables():
    df = run_experiment(n_scenarios=12, seed=5)
    assert len(df) == 12 * 4
    assert (df[df.policy == "A"].cost_index == 100).all()
    summary = policy_summary(df)
    assert list(summary.Policy.str[0]) == list(POLICIES)
    savings = paired_savings(df)
    shares = savings[["D cheaper (% of scenarios)", "Tie (%)", "D dearer (%)"]].sum(axis=1)
    assert all(math.isclose(s, 100) for s in shares)


def test_experiment_is_reproducible():
    a = run_experiment(n_scenarios=6, seed=11)
    b = run_experiment(n_scenarios=6, seed=11)
    assert np.allclose(a.total_cost, b.total_cost)
