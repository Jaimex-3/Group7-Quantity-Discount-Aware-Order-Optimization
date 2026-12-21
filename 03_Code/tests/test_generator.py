"""Calibrated demand generator."""

import numpy as np
import pandas as pd
import pytest

from qdopt.generator import TOLERANCES, DemandGenerator, build_generators, fidelity_table, series_stats


def weekly_series(n=547, seed=0, zero_saturday=True):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    level = 30 + 10 * np.sin(2 * np.pi * t / 365)
    x = rng.poisson(level * rng.gamma(2.0, 0.5, n))
    if zero_saturday:
        x[t % 7 == 5] = 0
    return x


def lumpy_series(n=547, seed=1):
    rng = np.random.default_rng(seed)
    occ = rng.random(n) < 0.35
    return np.where(occ, rng.choice([1, 5, 40, 200], n), 0)


@pytest.mark.parametrize("cls, method", [("erratic", "stl"), ("smooth", "stl"), ("lumpy", "occurrence"),
                                         ("intermittent", "occurrence")])
def test_method_follows_demand_class(cls, method):
    g = DemandGenerator(weekly_series() if method == "stl" else lumpy_series(), cls)
    assert g.method == method


@pytest.mark.parametrize("cls, series", [("erratic", weekly_series()), ("lumpy", lumpy_series())])
def test_paths_are_reproducible_integer_and_nonnegative(cls, series):
    g = DemandGenerator(series, cls)
    a = g.generate(365, np.random.default_rng(7))
    b = g.generate(365, np.random.default_rng(7))
    c = g.generate(365, np.random.default_rng(8))
    assert len(a) == 365 and a.dtype == np.int64 and (a >= 0).all()
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_stl_keeps_weekly_zero_days_and_level():
    x = weekly_series()
    g = DemandGenerator(x, "erratic")
    paths = np.array([g.generate(len(x), np.random.default_rng(i), start=0) for i in range(20)])
    assert paths.mean() == pytest.approx(x.mean(), rel=0.10)
    sat = np.arange(len(x)) % 7 == 5
    assert paths[:, sat].mean() < 0.25 * paths[:, ~sat].mean()


def test_occurrence_model_matches_zero_share_and_sizes():
    x = lumpy_series()
    g = DemandGenerator(x, "lumpy")
    paths = np.array([g.generate(len(x), np.random.default_rng(i), start=0) for i in range(20)])
    assert (paths == 0).mean() == pytest.approx((x == 0).mean(), abs=0.03)
    assert set(np.unique(paths[paths > 0])) <= set(np.unique(x[x > 0]))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        DemandGenerator(np.zeros(100), "lumpy")
    with pytest.raises(ValueError):
        DemandGenerator(np.ones(10), "smooth")
    with pytest.raises(ValueError, match="unknown method"):
        DemandGenerator(lumpy_series(), "lumpy", method="magic")
    g = DemandGenerator(lumpy_series(100), "lumpy")
    with pytest.raises(ValueError):
        g.generate(101, np.random.default_rng(0))


def test_series_stats():
    s = series_stats(np.array([0, 2, 0, 2, 0, 2, 0, 2]))
    assert s["mean"] == 1 and s["zero_share"] == 0.5 and s["adi"] == 2 and s["cv2"] == 0
    assert s["acf1"] == pytest.approx(-7 / 8)
    assert np.isnan(series_stats(np.zeros(4))["cv"])


def test_fidelity_table_and_builder():
    idx = pd.date_range("2009-12-01", periods=547)
    cal = pd.DataFrame({"E1": weekly_series(), "L1": lumpy_series()}, index=idx)
    sel = pd.DataFrame({"StockCode": ["E1", "L1"], "demand_class": ["erratic", "lumpy"]})
    gens = build_generators(cal, sel)
    fid = fidelity_table(gens, n_paths=5, seed=1)
    assert len(fid) == 2 * len(TOLERANCES)
    assert set(fid.metric) == set(TOLERANCES)
    mean_rows = fid[fid.metric == "mean"]
    assert mean_rows.within_tolerance.all()
    assert (fid.within_tolerance == (fid.difference.abs() <= fid.tolerance)).all()
