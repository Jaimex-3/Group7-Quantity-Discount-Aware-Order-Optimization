"""Experiment helpers, calibrated runs, sensitivity transforms and figures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qdopt.experiment import (
    calibrated_scenario,
    paired_savings,
    policy_summary,
    product_level_savings,
    rq3_factors,
    run_experiment,
    savings_by,
)
from qdopt.generator import DemandGenerator
from qdopt.report import (
    fig_cost_index,
    fig_generator_example,
    fig_rq3_heatmap,
    fig_saving_distribution,
    fig_sensitivity,
)
from qdopt.scenarios import random_scenario
from qdopt.sensitivity import FACTORS, move_breaks, run_sensitivity, scale_discounts, summarize, transform_for
from qdopt.schedule import PriceSchedule


def _gens():
    rng = np.random.default_rng(3)
    t = np.arange(547)
    erratic = rng.poisson(20 * rng.gamma(2, 0.5, 547))
    erratic[t % 7 == 5] = 0
    lumpy = np.where(rng.random(547) < 0.3, rng.choice([2, 10, 80], 547), 0)
    return {"E1": DemandGenerator(erratic, "erratic"), "L1": DemandGenerator(lumpy, "lumpy")}


@pytest.fixture(scope="module")
def synthetic():
    return run_experiment(12, seed=5)


@pytest.fixture(scope="module")
def calibrated():
    return run_experiment(8, seed=5, generators=_gens())


# --------------------------------------------------------------------------- synthetic


def test_savings_by_groups_and_ci(synthetic):
    t = savings_by(synthetic, "discount_type")
    assert list(t.discount_type) == ["all_units", "incremental"] and t.n.sum() == 12
    wide = synthetic.pivot(index="scenario_id", columns="policy", values="total_cost")
    s = 100 * (wide.B - wide.D) / wide.B
    au = synthetic[(synthetic.policy == "D") & (synthetic.discount_type == "all_units")].scenario_id
    assert t.iloc[0]["D vs B saving (%)"] == pytest.approx(s.loc[au].mean())


def test_rq3_factors_synthetic(synthetic):
    t = rq3_factors(synthetic)
    assert set(t.Factor) == {"Holding rate", "Demand variability (cv)", "Demand pattern", "Capacity limit",
                             "Budget limit", "Shelf-life limit"}
    for f, g in t.groupby("Factor"):
        assert g.n.sum() == 12, f
    assert {"low (<= 0.5)", "high (> 0.5)"} >= set(t[t.Factor == "Demand variability (cv)"].Level)


def test_cover_days_changes_only_policy_a():
    a = run_experiment(6, seed=9, cover_days=15)
    b = run_experiment(6, seed=9, cover_days=60)
    for p in "BCD":
        assert np.allclose(a[a.policy == p].total_cost.values, b[b.policy == p].total_cost.values)
    sa, sb = a[a.policy == "A"], b[b.policy == "A"]
    assert (sb.avg_on_hand.values > sa.avg_on_hand.values).all()


def test_synthetic_scenarios_unchanged_by_calibrated_options():
    a = random_scenario(1, 42, "all_units")
    assert a.product is None and a.demand_class is None
    b = random_scenario(1, 42, "all_units")
    assert a.profile == b.profile and a.capacity == b.capacity and a.budget == b.budget
    assert a.schedule.breaks == b.schedule.breaks


# --------------------------------------------------------------------------- calibrated


def test_calibrated_scenarios_alternate_products_and_types(calibrated):
    d = calibrated[calibrated.policy == "D"]
    assert list(d["product"]) == ["E1", "L1"] * 4
    assert list(d.discount_type) == ["all_units"] * 2 + ["incremental"] * 2 + ["all_units"] * 2 + ["incremental"] * 2
    assert set(d.demand_class) == {"erratic", "lumpy"}
    assert (calibrated.demand_units > 0).all()
    assert (calibrated[calibrated.policy == "D"].orders_violating == 0).all()


def test_calibrated_run_is_reproducible(calibrated):
    again = run_experiment(8, seed=5, generators=_gens())
    pd.testing.assert_frame_equal(calibrated, again)


def test_calibrated_scenario_uses_real_level():
    g = _gens()["E1"]
    sc = calibrated_scenario(0, 123, "E1", g, "all_units")
    assert sc.profile.mean_daily == pytest.approx(g.series.mean())
    assert sc.profile.cv == pytest.approx(g.series.std(ddof=1) / g.series.mean())
    assert sc.product == "E1" and sc.demand_class == "erratic"


def test_holdout_uses_given_series():
    gens = _gens()
    hold = {"E1": np.full(192, 3), "L1": np.zeros(192, dtype=int)}
    df = run_experiment(4, seed=5, generators=gens, holdout=hold)
    e1 = df[df["product"] == "E1"]
    assert (e1.demand_units == 3 * 192).all()
    assert (df[df["product"] == "L1"].demand_units == 0).all()


def test_holdout_needs_history():
    from qdopt.simulation import run_scenario

    sc = random_scenario(0, 1)
    with pytest.raises(ValueError, match="history"):
        run_scenario(sc, future=np.ones(10))


def test_rq3_factors_calibrated_uses_median_split_and_classes(calibrated):
    t = rq3_factors(calibrated)
    pattern = t[t.Factor == "Demand pattern"]
    assert set(pattern.Level) == {"erratic", "lumpy"}
    cv = t[t.Factor == "Demand variability (cv)"]
    assert all(lv.startswith(("low (<=", "high (>")) for lv in cv.Level)


def test_summary_tables(calibrated):
    s = policy_summary(calibrated)
    assert s["Cost index (A = 100)"].iloc[0] == pytest.approx(100)
    p = paired_savings(calibrated)
    assert list(p.Comparison) == ["D vs A", "D vs B", "D vs C"]


# --------------------------------------------------------------------------- sensitivity


def test_scale_discounts_and_move_breaks():
    s = PriceSchedule([(1, 10.0), (100, 9.5), (500, 9.0)], "incremental")
    t = scale_discounts(s, 0.2)
    assert [b.unit_price for b in t.breaks] == [10.0, 9.0, 8.0]
    assert t.discount_type == s.discount_type
    m = move_breaks(s, 1000)
    assert [b.min_qty for b in m.breaks] == [1, 200, 1000]
    tiny = move_breaks(s, 2)  # breaks stay strictly increasing
    assert [b.min_qty for b in tiny.breaks] == [1, 2, 3]


@pytest.mark.parametrize("factor", list(FACTORS))
def test_transform_sets_one_factor(factor):
    sc = random_scenario(0, 11, "all_units")
    level = FACTORS[factor][1]
    f = transform_for(factor, level)
    if factor == "cover_days":
        assert f is None
        return
    new = f(sc)
    if factor == "S":
        assert new.ordering_cost == level
    elif factor == "h":
        assert new.holding_rate == level
    elif factor == "lead_time":
        assert new.lead_time_days == level
    elif factor == "penalty":
        assert new.lost_sale_penalty == pytest.approx(level * sc.schedule.base_price)
    elif factor == "max_discount":
        assert new.max_discount == pytest.approx(level, abs=1e-4)
    elif factor == "break_multiple":
        from qdopt.optimizer import eoq

        q = eoq(sc.profile.mean_daily * 365, sc.ordering_cost, sc.holding_rate, sc.schedule.base_price)
        assert new.schedule.breaks[-1].min_qty == max(2, round(level * q)) or abs(new.schedule.breaks[-1].min_qty - level * q) <= 1
    assert new.holding_rate == level or factor != "h"


def test_unknown_factor():
    with pytest.raises(ValueError):
        transform_for("colour", 1)(random_scenario(0, 1))


def test_run_sensitivity_small(tmp_path):
    seen = []
    t = run_sensitivity(_gens(), 4, seed=2, factors={"max_discount": [0.01, 0.3], "cover_days": [15]},
                        progress=seen.append)
    assert len(t) == len(seen) == 3
    assert {"D vs B saving (%)", "D orders at a discount (%)", "C vs B saving (%)"} <= set(t.columns)
    deep = t[(t.factor == "max_discount") & (t.level == 0.3)].iloc[0]
    flat = t[(t.factor == "max_discount") & (t.level == 0.01)].iloc[0]
    assert deep["D vs B saving (%)"] > flat["D vs B saving (%)"]
    fig_sensitivity(t, tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 1000


def test_summarize_counts(calibrated):
    s = summarize(calibrated)
    assert s["n"] == 8
    assert 0 <= s["D orders at a discount (%)"] <= 100


# --------------------------------------------------------------------------- figures


def test_figures_are_written(tmp_path, synthetic, calibrated):
    fig_cost_index(synthetic, tmp_path / "a.png")
    fig_cost_index(calibrated, tmp_path / "a2.png", "calibrated demand")
    fig_saving_distribution(synthetic, tmp_path / "b.png")
    table = fig_rq3_heatmap(synthetic, tmp_path / "c.png")
    assert table.shape == (3, 4)
    gens = _gens()
    cal = pd.DataFrame({k: g.series for k, g in gens.items()}, index=pd.date_range("2009-12-01", periods=547))
    fig_generator_example(cal, gens, ["E1", "L1"], tmp_path / "d.png", n_paths=3)
    for name in ["a.png", "a2.png", "b.png", "c.png", "d.png"]:
        assert (tmp_path / name).stat().st_size > 1000, name


def _toy_results():
    """Two products, two scenarios each; D saves 10/20 % (P1) and 0/40 % (P2) vs B."""
    rows = []
    costs = {1: ("P1", 100, 90, 100, True), 2: ("P1", 100, 80, 100, False),
             3: ("P2", 100, 100, 100, True), 4: ("P2", 100, 60, 100, False)}
    for sid, (prod, a, d, b, shelf) in costs.items():
        for pol, cost in (("A", a), ("B", b), ("C", b), ("D", d)):
            rows.append({"scenario_id": sid, "policy": pol, "total_cost": cost, "product": prod,
                         "discount_type": "all_units" if sid % 2 else "incremental", "has_shelf_life": shelf})
    return pd.DataFrame(rows)


def test_product_level_savings_averages_products_first():
    t = product_level_savings(_toy_results()).set_index(["Comparison", "Subset"])
    row = t.loc[("D vs B", "all scenarios")]
    assert row["Products"] == 2 and row["Scenarios"] == 4
    assert row["Mean saving over product means (%)"] == pytest.approx(17.5)  # (15 + 20) / 2
    # t-interval with 1 degree of freedom over the product means 15 and 20
    assert row["95% CI low"] == pytest.approx(17.5 - 12.706 * 2.5, abs=1e-2)
    shelf = t.loc[("D vs B", "shelf-life limit present")]
    assert shelf["Mean saving over product means (%)"] == pytest.approx(5.0)  # (10 + 0) / 2
    assert ("D vs A", "all scenarios") in t.index and ("D vs A", "all_units tiers") not in t.index


def test_product_level_savings_matches_scenarios_when_balanced(calibrated):
    t = product_level_savings(calibrated)
    overall = t[(t.Comparison == "D vs B") & (t.Subset == "all scenarios")].iloc[0]
    assert overall["Mean saving over product means (%)"] == pytest.approx(overall["Mean saving over scenarios (%)"])
    assert overall["95% CI low"] <= overall["Mean saving over product means (%)"] <= overall["95% CI high"]


def test_product_level_ci_script(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("plci", Path(__file__).resolve().parents[1] / "scripts" / "product_level_ci.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--tables", str(tmp_path)]) == 1  # nothing to read
    _toy_results().to_csv(tmp_path / "holdout_results.csv", index=False)
    assert mod.main(["--tables", str(tmp_path)]) == 0
    assert (tmp_path / "holdout_product_level_ci.csv").exists()
