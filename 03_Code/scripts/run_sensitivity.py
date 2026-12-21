"""One-factor-at-a-time sensitivity analysis on the calibrated scenarios (RQ3).

Run from the 03_Code folder after scripts/prepare_data.py:
    python scripts/run_sensitivity.py                 # 40 products x 16 scenarios per level, seed 2026

Writes outputs/tables/sensitivity.csv and outputs/figures/fig11_sensitivity.png.
Factors and levels are listed in qdopt/sensitivity.py (FACTORS). Takes a few minutes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from qdopt.report import fig_sensitivity  # noqa: E402
from qdopt.sensitivity import run_sensitivity  # noqa: E402
from run_simulation import load_generators  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-product", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()

    gens = load_generators(args.data)
    n = len(gens) * args.per_product

    def progress(r):
        print(f"  {r['factor']:<15} {r['level']:>6g}   D vs B {r['D vs B saving (%)']:6.2f}%   "
              f"D vs A {r['D vs A saving (%)']:6.2f}%   D at a discount {r['D orders at a discount (%)']:5.1f}%", flush=True)

    print(f"{n} calibrated scenarios per level, seed {args.seed}")
    table = run_sensitivity(gens, n, args.seed, progress=progress)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "tables" / "sensitivity.csv", index=False, float_format="%.3f")
    fig_sensitivity(table, args.out / "figures" / "fig11_sensitivity.png")
    pd.set_option("display.width", 200)
    print(f"\nWritten: {args.out / 'tables' / 'sensitivity.csv'} and fig11_sensitivity.png")


if __name__ == "__main__":
    main()
