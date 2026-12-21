"""Online Retail II preparation on small hand-made tables."""

import numpy as np
import pandas as pd
import pytest

from qdopt import data


def raw_rows():
    rows = [
        # invoice, code, description, qty, date, price, sheet
        ("100", "85123A", "HEART", 6, "2009-12-01 09:00", 2.5, 1),
        ("100", "85123a", "HEART", 4, "2009-12-01 09:00", 2.5, 1),  # lower-case code: same product
        ("101", "22197", "POPCORN", 10, "2009-12-03 10:00", 0.8, 1),
        ("101", "22197", "POPCORN", 10, "2009-12-03 10:00", 0.8, 1),  # exact duplicate
        ("C102", "22197", "POPCORN", -3, "2009-12-03 11:00", 0.8, 1),  # cancellation
        ("103", "22197", "POPCORN", -2, "2009-12-04 11:00", 0.8, 1),  # negative quantity
        ("104", "22197", "POPCORN", 5, "2009-12-04 12:00", 0.0, 1),  # zero price
        ("105", "POST", "POSTAGE", 1, "2009-12-04 12:00", 18.0, 1),  # non-product
        ("106", "gift_0001_20", "VOUCHER", 1, "2009-12-04 12:00", 17.0, 1),
        ("107", "ADJUST2", "ADJ", 1, "2009-12-04 12:00", 1.0, 1),
        ("108", "DCGS0058", "GUM", 1, "2009-12-04 12:00", 1.0, 1),
        ("109", " 47503J ", "TOOLS", 2, "2009-12-05 12:00", 3.0, 1),  # stray spaces
        ("110", "21212", None, 3, "2009-12-05 12:00", 0.5, 1),  # empty description
        ("100", "85123A", "HEART", 6, "2009-12-01 09:00", 2.5, 2),  # sheet overlap copy
        ("200", "21212", "CASES", 24, "2009-12-06 12:00", 0.5, 2),
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "sheet"])
    df["InvoiceDate"] = pd.to_datetime(df.InvoiceDate)
    df["Customer ID"] = 1.0
    df["Country"] = "UK"
    return df


def test_cleaning_steps_and_counts():
    clean, steps = data.clean(raw_rows())
    removed = dict(zip(steps.step.str[:1], steps.removed))
    assert removed == {"1": 1, "2": 1, "3": 1, "4": 1, "5": 1, "6": 4, "7": 1}
    assert (steps.rows_before - steps.rows_after == steps.removed).all()
    assert steps.rows_after.iloc[-1] == len(clean) == 5
    assert set(clean.StockCode) == {"85123A", "22197", "47503J", "21212"}


def test_non_product_rules():
    for code in ["POST", "dot", "M", "BANK CHARGES", "AMAZONFEE", "ADJUST", "TEST001", "gift_0001_10", "DCGSSBOY", "C2"]:
        assert data.is_non_product(code), code
    for code in ["85123A", "22197", " 47503J ", "79323w"]:
        assert not data.is_non_product(code), code


def test_daily_demand_fills_calendar_days_and_split():
    clean, _ = data.clean(raw_rows())
    daily = data.daily_demand(clean, pd.Timestamp("2009-12-01"), pd.Timestamp("2009-12-10"))
    assert len(daily) == 10 and daily.index.freqstr == "D"
    assert daily.loc["2009-12-01", "85123A"] == 10  # 6 + 4 (case variants merged)
    assert daily.loc["2009-12-02"].sum() == 0  # no sale -> 0
    assert daily.dtypes.eq(np.int64).all()
    full = data.daily_demand(clean)
    cal, hold = data.split(full)
    assert cal.index[-1] == data.CALIBRATION_END and hold.index[0] == data.HOLDOUT_START
    assert len(cal) == 547 and len(hold) == 192


def test_descriptions_most_frequent():
    clean, _ = data.clean(raw_rows())
    assert data.descriptions(clean)["21212"] == "CASES"


@pytest.mark.parametrize(
    "adi, cv2, cls",
    [(1.0, 0.2, "smooth"), (1.32, 0.49, "smooth"), (1.2, 0.8, "erratic"), (2.0, 0.3, "intermittent"), (2.0, 1.0, "lumpy")],
)
def test_syntetos_classes(adi, cv2, cls):
    assert data.classify(adi, cv2) == cls


def test_adi_cv2_and_stats():
    x = np.array([0, 4, 0, 4, 0, 0, 8, 0])
    adi, cv2 = data.adi_cv2(x)
    assert adi == pytest.approx(8 / 3)
    sizes = np.array([4, 4, 8])
    assert cv2 == pytest.approx((sizes.std() / sizes.mean()) ** 2)
    assert data.adi_cv2(np.zeros(5))[0] == float("inf")
    assert data.adi_cv2(np.array([0, 3]))[1] == 0.0
    s = data.demand_stats(x)
    assert s.demand_class == "intermittent" and s.zero_share == pytest.approx(5 / 8)


def _calendar(series: dict) -> pd.DataFrame:
    idx = pd.date_range("2010-01-01", periods=120, freq="D")
    return pd.DataFrame(series, index=idx)


def test_product_table_and_selection_rule():
    rng = np.random.default_rng(0)
    n = 120
    smooth = 20 + rng.integers(0, 3, n)  # every day, small variation
    erratic = rng.choice([1, 50], n) * 1  # every day, large variation
    intermittent = np.where(np.arange(n) % 3 == 0, 30, 0)
    lumpy_a = np.where(np.arange(n) % 2 == 0, rng.choice([1, 200], n), 0)
    lumpy_b = np.where(np.arange(n) % 4 == 0, rng.choice([1, 200], n), 0)
    small = np.where(np.arange(n) == 5, 3, 0)  # too few units, sold in one month only
    never = np.zeros(n, dtype=int)  # not sold in the period: left out
    cal = _calendar({"S": smooth, "E": erratic, "I": intermittent, "LA": lumpy_a, "LB": lumpy_b, "X": small, "N": never})
    table = data.product_table(cal, pd.Series({"S": "smooth one"}))
    assert "N" not in set(table.StockCode)
    cls = dict(zip(table.StockCode, table.demand_class))
    assert cls == {"S": "smooth", "E": "erratic", "I": "intermittent", "LA": "lumpy", "LB": "lumpy", "X": "intermittent"}
    sel = data.select_products(table, target=4, min_units=100)
    # all non-lumpy eligible products, then the most active lumpy one; X is not eligible
    assert list(sel.StockCode) == ["S", "E", "I", "LA"]
    assert sel.Description.iloc[0] == "smooth one"
    assert list(data.select_products(table, target=2, min_units=100).StockCode) == ["E", "S"] or \
        len(data.select_products(table, target=2, min_units=100)) == 2


def test_load_raw_reads_both_sheets(tmp_path):
    df = raw_rows().drop(columns="sheet")
    path = tmp_path / "online_retail_II.xlsx"
    with pd.ExcelWriter(path) as w:
        df.iloc[:5].to_excel(w, sheet_name=data.SHEETS[0], index=False)
        df.iloc[5:].to_excel(w, sheet_name=data.SHEETS[1], index=False)
    raw = data.load_raw(path)
    assert len(raw) == len(df)
    assert raw.sheet.tolist() == [1] * 5 + [2] * (len(df) - 5)
    assert raw.StockCode.dtype == object or str(raw.StockCode.dtype).startswith("str")
