"""Run the policy comparison (A-D) and write the result tables and figures.

Run from the 02_Code folder:
    python scripts/run_simulation.py                        # synthetic demand, 500 scenarios, seed 2026
    python scripts/run_simulation.py -n 200 --seed 7
    python scripts/run_simulation.py --demand calibrated    # 40 Online Retail II products x 16 = 640 scenarios
    python scripts/run_simulation.py --demand calibrated --holdout   # real Jun-Dec 2011 demand, run ONCE

Synthetic demand writes outputs/tables/{summary_by_policy, paired_savings_D,
rq3_factors, per_scenario_results}.csv and outputs/figures/fig1-fig3.
Calibrated demand (needs scripts/prepare_data.py first) writes the same
tables with the prefix "calibrated_" and figures fig5-fig7. The holdout run
writes holdout_*.csv and refuses to overwrite an earlier holdout result
unless --force-holdout is given: the held-out period is used only once.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from qdopt.experiment import (  # noqa: E402
    paired_savings,
    policy_summary,
    product_level_savings,
    rq3_factors,
    run_experiment,
    savings_by,
)
from qdopt.report import fig_cost_index, fig_rq3_heatmap, fig_saving_distribution  # noqa: E402


def load_generators(processed: Path) -> dict:
    from qdopt.generator import build_generators

    sel = pd.read_csv(processed / "selected_products.csv", dtype={"StockCode": str})
    cal = pd.read_csv(processed / "daily_calibration.csv", index_col=0, parse_dates=True)
    cal.columns = cal.columns.astype(str)
    return build_generators(cal, sel)


def load_holdout(processed: Path) -> dict:
    hold = pd.read_csv(processed / "daily_holdout.csv", index_col=0, parse_dates=True)
    hold.columns = hold.columns.astype(str)
    return {c: hold[c].to_numpy() for c in hold.columns}


def ranking(summary: pd.DataFrame) -> str:
    s = summary.sort_values("Cost index (A = 100)")
    return " < ".join(p.split()[0] for p in s.Policy)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demand", choices=["synthetic", "calibrated"], default="synthetic")
    ap.add_argument("-n", "--scenarios", type=int, default=None,
                    help="number of scenarios (synthetic default 500; calibrated default products x --per-product)")
    ap.add_argument("--per-product", type=int, default=16, help="calibrated: scenarios per product (default 16)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cover-days", type=float, default=30,
                    help="policy A: days of mean demand above the reorder point (default 30)")
    ap.add_argument("--holdout", action="store_true", help="calibrated: evaluate on the real held-out demand (once)")
    ap.add_argument("--force-holdout", action="store_true", help="allow overwriting an earlier holdout result")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()

    figs = args.out / "figures"
    out = args.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    if args.holdout and args.demand != "calibrated":
        ap.error("--holdout needs --demand calibrated")

    gens = holdout = None
    if args.demand == "calibrated":
        gens = load_generators(args.data)
        n = args.scenarios or len(gens) * args.per_product
        prefix, label = "calibrated_", "demand calibrated on Online Retail II"
        if args.holdout:
            marker = out / "holdout_results.csv"
            if marker.exists() and not args.force_holdout:
                sys.exit(f"{marker} exists: the held-out period is used only once (use --force-holdout to rerun).")
            holdout = load_holdout(args.data)
            prefix, label = "holdout_", "real held-out demand, Jun - Dec 2011"
    else:
        n = args.scenarios or 500
        prefix, label = "", "synthetic demand"

    df = run_experiment(n, args.seed, args.cover_days, generators=gens, holdout=holdout)

    summary = policy_summary(df)
    savings = paired_savings(df, "D")
    by_type = savings_by(df, "discount_type")
    factors = rq3_factors(df)
    tables = [
        ("Metrics by policy", summary),
        ("Paired saving of policy D", savings),
        ("RQ2: D vs B saving by discount structure", by_type),
        ("RQ3: D vs B saving by factor", factors),
    ]
    if args.holdout:
        df.to_csv(out / "holdout_results.csv", index=False, float_format="%.4f")
        summary.to_csv(out / "holdout_summary_by_policy.csv", index=False, float_format="%.3f")
        savings.to_csv(out / "holdout_paired_savings_D.csv", index=False, float_format="%.3f")
        by_type.to_csv(out / "holdout_savings_by_discount_type.csv", index=False, float_format="%.3f")
        by_class = savings_by(df, "demand_class")
        tables.append(("D vs B saving by demand class", by_class))
        by_product = product_level_savings(df)
        by_product.to_csv(out / "holdout_product_level_ci.csv", index=False, float_format="%.3f")
        tables.append(("D saving, 95% CI clustered by product", by_product))
        cal_summary = out / "calibrated_summary_by_policy.csv"
        if cal_summary.exists():
            gen_rank = ranking(pd.read_csv(cal_summary))
            hold_rank = ranking(summary)
            comp = pd.DataFrame([{"run": "generated scenarios", "ranking (cheapest first)": gen_rank},
                                 {"run": "held-out real demand", "ranking (cheapest first)": hold_rank}])
            comp.to_csv(out / "holdout_ranking.csv", index=False)
            tables.append(("Policy ranking by mean cost index", comp))
        (args.out / "logs").mkdir(parents=True, exist_ok=True)
        with open(args.out / "logs" / "holdout_run.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} holdout run: {n} scenarios, seed {args.seed}, "
                    f"cover {args.cover_days:g} days\n")
    else:
        df.to_csv(out / f"{prefix}per_scenario_results.csv", index=False, float_format="%.4f")
        summary.to_csv(out / f"{prefix}summary_by_policy.csv", index=False, float_format="%.3f")
        savings.to_csv(out / f"{prefix}paired_savings_D.csv", index=False, float_format="%.3f")
        factors.to_csv(out / f"{prefix}rq3_factors.csv", index=False, float_format="%.3f")
        if prefix:
            by_type.to_csv(out / f"{prefix}savings_by_discount_type.csv", index=False, float_format="%.3f")
            by_class = savings_by(df, "demand_class")
            by_class.to_csv(out / f"{prefix}savings_by_demand_class.csv", index=False, float_format="%.3f")
            tables.append(("D vs B saving by demand class", by_class))
            by_product = product_level_savings(df)
            by_product.to_csv(out / f"{prefix}product_level_ci.csv", index=False, float_format="%.3f")
            tables.append(("D saving, 95% CI clustered by product", by_product))

    nums = {"": (1, 2, 3), "calibrated_": (5, 6, 7), "holdout_": (8, 9, 10)}[prefix]
    fig_cost_index(df, figs / f"fig{nums[0]}_{prefix}cost_index.png", label)
    fig_saving_distribution(df, figs / f"fig{nums[1]}_{prefix}saving_distribution.png")
    rq3 = fig_rq3_heatmap(df, figs / f"fig{nums[2]}_{prefix}rq3_heatmap.png")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"{n} scenarios, seed {args.seed}, policy A cover {args.cover_days:g} days ({label})\n")
    for title, table in tables:
        print(title)
        print(table.round(2).to_string(index=False), "\n")
    print("RQ3: D vs B saving (%) by deepest discount (rows) and break position / EOQ (columns)")
    print(rq3.to_string(), "\n")
    print(f"Written: {out}/{prefix}*.csv and {figs}/fig*{prefix}*.png")


if __name__ == "__main__":
    main()
