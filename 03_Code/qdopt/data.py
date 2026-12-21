"""Online Retail II: cleaning, daily demand series, chronological split and
Syntetos demand classification (objective O4).

Source: D. Chen, "Online Retail II", UCI Machine Learning Repository (no. 502),
CC BY 4.0. The Excel file has two sheets, "Year 2009-2010" and
"Year 2010-2011". The sheets overlap: the invoices of 1-9 December 2010 are in
both, so the copies in the second sheet are dropped.

Cleaning (in this order, row counts logged before and after each step):

1. drop the sheet overlap (invoices of sheet 2 that already appear in sheet 1);
2. drop exact duplicate rows;
3. drop cancellations (invoice number starting with "C");
4. drop rows with Quantity <= 0;
5. drop rows with Price <= 0;
6. drop non-product codes (``NON_PRODUCT_CODES``, ``NON_PRODUCT_PREFIXES``)
   and any code that is not a product code (``PRODUCT_CODE_PATTERN``);
7. drop rows with an empty description.

Stock codes are stripped and upper-cased first: the data has the same product
under "85014A" and "85014a".

Daily series use **calendar days**, with 0 on days without a sale. The shop
has (almost) no sales on Saturdays and is closed on UK bank holidays and
over Christmas, so these days are real zero-demand days for the buyer: stock
is not consumed and holding cost still accrues. 604 of the 739 calendar days
in the data have at least one sale.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SHEETS = ("Year 2009-2010", "Year 2010-2011")

# Non-product codes found in the data (postage, fees, manual adjustments,
# samples, vouchers, test items). Compared after upper-casing.
NON_PRODUCT_CODES = frozenset(
    {
        "POST",  # postage
        "DOT",  # dotcom postage
        "M",  # manual
        "D",  # discount
        "C2",  # carriage
        "C3",
        "S",  # samples
        "B",  # adjust bad debt
        "BANK CHARGES",
        "AMAZONFEE",
        "CRUK",  # CRUK commission
        "PADS",  # pads to match all cushions
        "GIFT",
        "SP1002",
    }
)
NON_PRODUCT_PREFIXES = ("ADJUST", "TEST", "GIFT_", "DCGS")  # DCGS: dotcom gift shop one-offs
# Real products have five digits and an optional letter suffix (e.g. 85123A).
PRODUCT_CODE_PATTERN = r"^\d{5}[A-Z]{0,2}$"

# Chronological split of the final project document (Section 5.4).
DATA_START = pd.Timestamp("2009-12-01")
CALIBRATION_END = pd.Timestamp("2011-05-31")
HOLDOUT_START = pd.Timestamp("2011-06-01")
DATA_END = pd.Timestamp("2011-12-09")

# Syntetos, Boylan and Croston (2005) cut-off values.
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


# --------------------------------------------------------------------------- loading


def load_raw(path: Path) -> pd.DataFrame:
    """Read both sheets; adds a ``sheet`` column (1 or 2)."""
    frames = pd.read_excel(path, sheet_name=list(SHEETS), dtype={"Invoice": str, "StockCode": str})
    parts = []
    for i, name in enumerate(SHEETS, start=1):
        f = frames[name].copy()
        f["sheet"] = i
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def is_non_product(code: str) -> bool:
    c = str(code).strip().upper()
    if c in NON_PRODUCT_CODES or c.startswith(NON_PRODUCT_PREFIXES):
        return True
    return re.match(PRODUCT_CODE_PATTERN, c) is None


# --------------------------------------------------------------------------- cleaning


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cleaning steps. Returns (clean rows, step log)."""
    df = raw.copy()
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    steps: list[dict] = []

    def step(name: str, keep: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df[keep.values]
        steps.append({"step": name, "rows_before": before, "rows_after": len(df), "removed": before - len(df)})
        log.info("%-40s %9d -> %9d  (-%d)", name, before, len(df), before - len(df))

    if "sheet" in df.columns:
        in_sheet1 = set(df.loc[df.sheet == 1, "Invoice"])
        step("1 sheet overlap (Dec 1-9, 2010)", ~((df.sheet == 2) & df.Invoice.isin(in_sheet1)))
        df = df.drop(columns="sheet")
    else:  # pragma: no cover - single-sheet input
        steps.append({"step": "1 sheet overlap (Dec 1-9, 2010)", "rows_before": len(df), "rows_after": len(df), "removed": 0})
    step("2 exact duplicate rows", ~df.duplicated())
    step("3 cancellations (Invoice starts with C)", ~df.Invoice.str.startswith("C"))
    step("4 Quantity <= 0", df.Quantity > 0)
    step("5 Price <= 0", df.Price > 0)
    code = df.StockCode
    non_product = code.isin(NON_PRODUCT_CODES) | code.str.startswith(NON_PRODUCT_PREFIXES) | ~code.str.match(PRODUCT_CODE_PATTERN)
    step("6 non-product codes", ~non_product)
    desc = df.Description.astype("string").str.strip()
    step("7 empty description", desc.notna() & (desc != ""))
    df = df.reset_index(drop=True)
    return df, pd.DataFrame(steps)


# --------------------------------------------------------------------------- series


def daily_demand(df: pd.DataFrame, start: pd.Timestamp = DATA_START, end: pd.Timestamp = DATA_END) -> pd.DataFrame:
    """Units sold per calendar day (rows) and stock code (columns); 0 when nothing was sold."""
    day = df.InvoiceDate.dt.normalize()
    mask = (day >= start) & (day <= end)
    q = df[mask].groupby([day[mask], df.StockCode[mask]]).Quantity.sum()
    wide = q.unstack(fill_value=0)
    wide = wide.reindex(pd.date_range(start, end, freq="D", name="date"), fill_value=0)
    wide.columns.name = "StockCode"
    return wide.astype(np.int64)


def split(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibration (Dec 2009 - May 2011) and held-out (Jun - Dec 2011) parts."""
    return daily.loc[:CALIBRATION_END], daily.loc[HOLDOUT_START:]


def descriptions(df: pd.DataFrame) -> pd.Series:
    """Most frequent description per stock code."""
    d = df.dropna(subset=["Description"])
    return d.groupby("StockCode").Description.agg(lambda s: s.str.strip().value_counts().index[0])


# --------------------------------------------------------------------------- Syntetos classification


@dataclass(frozen=True)
class DemandStats:
    adi: float  # average inter-demand interval (days per demand day)
    cv2: float  # squared CV of the non-zero demand sizes
    demand_class: str
    mean_daily: float
    sd_daily: float
    zero_share: float


def classify(adi: float, cv2: float) -> str:
    if adi <= ADI_CUTOFF:
        return "smooth" if cv2 <= CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 <= CV2_CUTOFF else "lumpy"


def adi_cv2(x: np.ndarray) -> tuple[float, float]:
    """ADI = periods / demand periods; CV^2 of non-zero sizes (population sd)."""
    x = np.asarray(x, dtype=float)
    nz = x[x > 0]
    if len(nz) == 0:
        return float("inf"), float("nan")
    adi = len(x) / len(nz)
    cv2 = float((nz.std() / nz.mean()) ** 2) if len(nz) > 1 else 0.0
    return float(adi), cv2


def demand_stats(x: np.ndarray) -> DemandStats:
    x = np.asarray(x, dtype=float)
    adi, cv2 = adi_cv2(x)
    return DemandStats(
        adi=adi,
        cv2=cv2,
        demand_class=classify(adi, cv2),
        mean_daily=float(x.mean()),
        sd_daily=float(x.std(ddof=1)),
        zero_share=float((x == 0).mean()),
    )


# --------------------------------------------------------------------------- product selection

SELECTION_MIN_UNITS = 1000  # units sold in the calibration period
SELECTION_TARGET = 40  # products


def product_table(calibration: pd.DataFrame, desc: pd.Series | None = None) -> pd.DataFrame:
    """Statistics per product sold in the calibration period."""
    calibration = calibration.loc[:, calibration.sum() > 0]
    months = calibration.index.to_period("M")
    active_months = (calibration > 0).groupby(months).any().sum()
    rows = []
    for code in calibration.columns:
        x = calibration[code].to_numpy()
        s = demand_stats(x)
        rows.append(
            {
                "StockCode": code,
                "Description": None if desc is None else desc.get(code),
                "ADI": s.adi,
                "CV2": s.cv2,
                "demand_class": s.demand_class,
                "mean_daily": s.mean_daily,
                "sd_daily": s.sd_daily,
                "zero_share": s.zero_share,
                "active_day_share": 1 - s.zero_share,
                "active_months": int(active_months[code]),
                "total_units": int(x.sum()),
            }
        )
    return pd.DataFrame(rows)


def select_products(table: pd.DataFrame, target: int = SELECTION_TARGET, min_units: int = SELECTION_MIN_UNITS) -> pd.DataFrame:
    """Reproducible selection rule.

    Eligible: sold in every month of the calibration period and at least
    ``min_units`` units in total. All eligible smooth, erratic and
    intermittent products are kept (they are rare in this wholesale data);
    the remaining places go to the lumpy products with the highest share of
    active days (ties broken by volume, then by code).
    """
    n_months = int(table.active_months.max())
    elig = table[(table.active_months == n_months) & (table.total_units >= min_units)]
    rare = elig[elig.demand_class != "lumpy"]
    if len(rare) > target:
        rare = rare.sort_values(["total_units", "StockCode"], ascending=[False, True]).head(target)
    lumpy = elig[elig.demand_class == "lumpy"].sort_values(
        ["active_day_share", "total_units", "StockCode"], ascending=[False, False, True]
    )
    chosen = pd.concat([rare, lumpy.head(target - len(rare))])
    order = {"smooth": 0, "erratic": 1, "intermittent": 2, "lumpy": 3}
    chosen = chosen.assign(_o=chosen.demand_class.map(order)).sort_values(["_o", "StockCode"]).drop(columns="_o")
    return chosen.reset_index(drop=True)
