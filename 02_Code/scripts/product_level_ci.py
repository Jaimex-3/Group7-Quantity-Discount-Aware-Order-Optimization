"""95 % confidence intervals of policy D's saving, clustered by product.

The 640 scenarios reuse the demand series of 40 products, so scenarios of the
same product are not independent. This script re-analyses the results that
already exist (it does not simulate again, so the held-out period is not used
a second time) and writes, for each run that is present:

    outputs/tables/calibrated_product_level_ci.csv
    outputs/tables/holdout_product_level_ci.csv

Run from the 02_Code folder:
    python scripts/product_level_ci.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdopt.experiment import product_level_savings  # noqa: E402

RUNS = {
    "calibrated": "calibrated_per_scenario_results.csv",
    "holdout": "holdout_results.csv",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", type=Path, default=ROOT / "outputs" / "tables")
    args = ap.parse_args(argv)
    written = 0
    for run, name in RUNS.items():
        src = args.tables / name
        if not src.exists():
            print(f"skipped {run}: {src} not found")
            continue
        table = product_level_savings(pd.read_csv(src))
        dst = args.tables / f"{run}_product_level_ci.csv"
        table.to_csv(dst, index=False, float_format="%.3f")
        written += 1
        print(f"\n{run} ({src.name}) -> {dst.name}")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
