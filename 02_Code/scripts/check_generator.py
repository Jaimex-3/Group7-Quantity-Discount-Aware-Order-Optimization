"""Fidelity check of the calibrated demand generator (final document, Section 5.4).

Run from the 02_Code folder after scripts/prepare_data.py:
    python scripts/check_generator.py              # 50 paths per product, seed 2026

Writes
    outputs/tables/generator_fidelity.csv          one row per product and metric
    outputs/tables/generator_fidelity_summary.csv  share of products within tolerance, per metric
    outputs/figures/fig4_generator_example.png     real vs generated series for two products

Uses the calibration period only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qdopt.generator import TOLERANCES, build_generators, fidelity_table  # noqa: E402
from qdopt.report import fig_generator_example  # noqa: E402


def load_calibration(processed: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sel = pd.read_csv(processed / "selected_products.csv", dtype={"StockCode": str})
    cal = pd.read_csv(processed / "daily_calibration.csv", index_col=0, parse_dates=True)
    cal.columns = cal.columns.astype(str)
    return cal, sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()

    cal, sel = load_calibration(args.data)
    gens = build_generators(cal, sel)
    fid = fidelity_table(gens, args.paths, args.seed)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    fid.to_csv(args.out / "tables" / "generator_fidelity.csv", index=False, float_format="%.4f")

    summary = (
        fid.groupby(["metric", "method"])
        .agg(products=("StockCode", "count"), within_tolerance=("within_tolerance", "sum"),
             median_abs_difference=("difference", lambda d: float(np.median(np.abs(d)))),
             max_abs_difference=("difference", lambda d: float(np.max(np.abs(d)))))
        .reset_index()
    )
    summary["tolerance"] = summary.metric.map(lambda m: f"{TOLERANCES[m][1]:g} ({'relative' if TOLERANCES[m][0] == 'rel' else 'absolute'})")
    order = list(TOLERANCES)
    summary = summary.sort_values(["method", "metric"], key=lambda c: c.map(order.index) if c.name == "metric" else c)
    summary.to_csv(args.out / "tables" / "generator_fidelity_summary.csv", index=False, float_format="%.4f")

    per_product = fid.groupby("StockCode").within_tolerance.all()
    pd.set_option("display.width", 200)
    print(f"{len(gens)} products, {args.paths} generated paths each, seed {args.seed}\n")
    print(summary.to_string(index=False))
    print(f"\nProducts within tolerance on every metric: {int(per_product.sum())} of {len(per_product)}")
    failed = fid[~fid.within_tolerance]
    if len(failed):
        print("\nOutside tolerance:")
        print(failed[["StockCode", "demand_class", "metric", "real", "generated", "difference", "tolerance"]].to_string(index=False))

    examples = [sel[sel.demand_class == c].StockCode.iloc[0] for c in ("erratic", "lumpy") if (sel.demand_class == c).any()]
    fig_generator_example(cal, gens, examples, args.out / "figures" / "fig4_generator_example.png", seed=args.seed)
    print(f"\nWritten: {args.out / 'tables' / 'generator_fidelity.csv'} and fig4_generator_example.png")


if __name__ == "__main__":
    main()
