"""Prepare Online Retail II for the calibrated simulation (objective O4).

Run from the 02_Code folder after downloading the data set (see README):
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw data/raw/online_retail_II.xlsx

Writes
    data/processed/cleaning_steps.csv       row counts before/after each step
    data/processed/daily_calibration.csv    selected products, 01.12.2009-31.05.2011
    data/processed/daily_holdout.csv        selected products, 01.06.2011-09.12.2011
    data/processed/selected_products.csv    code, description, ADI, CV2, class, mean daily demand
    data/processed/calibration_products.csv statistics of every product (calibration period)
    outputs/logs/prepare_data.log

The holdout file is written here once and read only by the holdout check
(scripts/run_calibrated.py --holdout). Classification and selection use the
calibration period only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdopt import data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "online_retail_II.xlsx")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--log", type=Path, default=ROOT / "outputs" / "logs" / "prepare_data.log")
    ap.add_argument("--target", type=int, default=data.SELECTION_TARGET, help="number of products (default 40)")
    args = ap.parse_args()

    if not args.raw.exists():
        sys.exit(f"Raw file not found: {args.raw}\nDownload Online Retail II from the UCI repository (see README).")
    args.out.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("prepare_data")

    log.info("Reading %s (both sheets; this takes about a minute)", args.raw.name)
    raw = data.load_raw(args.raw)
    for i, name in enumerate(data.SHEETS, start=1):
        log.info("  sheet %-16s %9d rows", name, int((raw.sheet == i).sum()))
    log.info("  combined         %9d rows\n", len(raw))
    log.info("Non-product codes: %s", ", ".join(sorted(data.NON_PRODUCT_CODES)))
    log.info("Non-product prefixes: %s; product code pattern %s\n", ", ".join(data.NON_PRODUCT_PREFIXES),
             data.PRODUCT_CODE_PATTERN)

    log.info("Cleaning steps (rows before -> after)")
    clean, steps = data.clean(raw)
    steps.to_csv(args.out / "cleaning_steps.csv", index=False)
    log.info("\nClean rows: %d, products: %d, invoices: %d", len(clean), clean.StockCode.nunique(), clean.Invoice.nunique())

    daily = data.daily_demand(clean)
    trading = int((daily.sum(axis=1) > 0).sum())
    log.info("Daily series: %d calendar days (%s to %s), %d with at least one sale; zero-filled",
             len(daily), daily.index[0].date(), daily.index[-1].date(), trading)
    cal, hold = data.split(daily)
    log.info("Calibration: %s to %s (%d days); holdout: %s to %s (%d days)",
             cal.index[0].date(), cal.index[-1].date(), len(cal), hold.index[0].date(), hold.index[-1].date(), len(hold))

    table = data.product_table(cal, data.descriptions(clean))
    table.to_csv(args.out / "calibration_products.csv", index=False, float_format="%.4f")
    log.info("\nSyntetos classes, all %d products sold in the calibration period: %s",
             len(table), table.demand_class.value_counts().to_dict())
    n_months = int(table.active_months.max())
    elig = table[(table.active_months == n_months) & (table.total_units >= data.SELECTION_MIN_UNITS)]
    log.info("Eligible (sold in all %d months, >= %d units): %d products, %s", n_months, data.SELECTION_MIN_UNITS,
             len(elig), elig.demand_class.value_counts().to_dict())

    sel = data.select_products(table, args.target)
    out = sel[["StockCode", "Description", "ADI", "CV2", "demand_class", "mean_daily", "sd_daily", "zero_share", "total_units"]]
    out.to_csv(args.out / "selected_products.csv", index=False, float_format="%.4f")
    log.info("Selected %d products: %s", len(sel), sel.demand_class.value_counts().to_dict())

    codes = list(sel.StockCode)
    cal[codes].to_csv(args.out / "daily_calibration.csv")
    hold[codes].to_csv(args.out / "daily_holdout.csv")
    log.info("\nWritten to %s", args.out)


if __name__ == "__main__":
    main()
