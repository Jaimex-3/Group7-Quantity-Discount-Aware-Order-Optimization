"""Batch experiment: many scenarios, paired comparison, 95 % confidence intervals."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .demand import DemandProfile
from .scenarios import Scenario, random_scenario
from .simulation import POLICIES, POLICY_NAMES, run_scenario


def calibrated_scenario(scenario_id: int, seed: int, code: str, generator, discount_type: str | None = None) -> Scenario:
    """Scenario whose demand level comes from one real product; prices, costs
    and constraints are drawn from the same ranges as the synthetic ones."""
    x = np.asarray(generator.series, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    profile = DemandProfile(mean_daily=mean, cv=sd / mean, zero_day_prob=float((x == 0).mean()))
    return random_scenario(scenario_id, seed, discount_type, profile=profile, daily_sd=sd, product=code,
                           demand_class=generator.demand_class)


def run_experiment(
    n_scenarios: int = 500,
    seed: int = 2026,
    cover_days: float = 30,
    generators: dict | None = None,
    holdout: dict | None = None,
    transform=None,
) -> pd.DataFrame:
    """One row per (scenario, policy).

    * synthetic demand (default): half all-units, half incremental;
    * ``generators`` (stock code -> DemandGenerator): calibrated scenarios.
      Scenario ``i`` uses product ``i mod P`` (products in sorted order) and
      the discount type alternates per round, so with ``n_scenarios = k * P``
      every product gets ``k`` scenarios. Plans use the real calibration
      series, evaluation uses a generated year;
    * ``holdout`` (stock code -> real held-out demand): same scenarios, but
      evaluated on the real held-out series instead of a generated year;
    * ``transform(scenario) -> scenario``: one-factor changes for the
      sensitivity analysis.
    """
    codes = sorted(generators) if generators else []
    rows = []
    for i in range(n_scenarios):
        if codes:
            code = codes[i % len(codes)]
            kind = "all_units" if (i // len(codes)) % 2 == 0 else "incremental"
            sc = calibrated_scenario(i, seed * 100_000 + i, code, generators[code], kind)
        else:
            kind = "all_units" if i % 2 == 0 else "incremental"
            sc = random_scenario(i, seed * 100_000 + i, discount_type=kind)
        if transform is not None:
            sc = transform(sc)
        if holdout is not None:
            plan, results = run_scenario(sc, cover_days, history=generators[sc.product].series, future=holdout[sc.product])
        elif codes:
            plan, results = run_scenario(sc, cover_days, generator=generators[sc.product])
        else:
            plan, results = run_scenario(sc, cover_days)
        demand_class = sc.demand_class or ("intermittent" if sc.profile.is_intermittent else "smooth")
        for r in results:
            row = r.as_dict()
            row.update(
                discount_type=sc.discount_type,
                product=sc.product,
                demand_class=demand_class,
                intermittent=demand_class in ("intermittent", "lumpy"),
                max_discount=sc.max_discount,
                demand_cv=sc.profile.cv,
                # where the deepest discount starts, relative to the classic EOQ
                break_ratio=sc.schedule.breaks[-1].min_qty / plan.order_qty["B"],
                holding_rate=sc.holding_rate,
                ordering_cost_S=sc.ordering_cost,
                lead_time=sc.lead_time_days,
                has_capacity=sc.capacity is not None,
                has_budget=sc.budget is not None,
                has_shelf_life=sc.shelf_life_days is not None,
                order_qty=plan.order_qty.get(r.policy, np.nan),
                eoq_qty=plan.order_qty["B"],
                first_break=sc.schedule.breaks[1].min_qty if len(sc.schedule.breaks) > 1 else np.nan,
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    # Cost index: each policy's cost relative to policy A in the same scenario.
    cost_a = df[df.policy == "A"].set_index("scenario_id").total_cost
    df["cost_index"] = df.total_cost / df.scenario_id.map(cost_a) * 100
    return df


def _ci(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and normal-approximation 95 % CI (n is in the hundreds)."""
    x = np.asarray(x, dtype=float)
    m = x.mean()
    half = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, m - half, m + half


def policy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Table of metrics per policy (means over scenarios)."""
    out = []
    for p in POLICIES:
        g = df[df.policy == p]
        m, lo, hi = _ci(g.cost_index)
        out.append(
            {
                "Policy": POLICY_NAMES[p],
                "Cost index (A = 100)": m,
                "95% CI": f"{lo:.1f} - {hi:.1f}",
                "Discount captured (% of spend)": 100 * (g.discount_captured / g.purchase_spend).mean(),
                "Avg. stock (% of A)": 100 * (g.avg_on_hand.values / df[df.policy == "A"].avg_on_hand.values).mean(),
                "Stockout rate (%)": 100 * g.stockout_rate.mean(),
                "Expired stock (% of spend)": 100 * (g.expired_value / g.purchase_spend).mean(),
                "Orders violating a constraint (%)": 100 * g.orders_violating.sum() / g.orders.sum(),
            }
        )
    return pd.DataFrame(out)


def paired_savings(df: pd.DataFrame, target: str = "D") -> pd.DataFrame:
    """Saving of ``target`` vs each other policy, % of the other policy's cost."""
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    out = []
    for p in POLICIES:
        if p == target:
            continue
        s = 100 * (wide[p] - wide[target]) / wide[p]
        m, lo, hi = _ci(s.values)
        out.append(
            {
                "Comparison": f"{target} vs {p}",
                "Mean saving (%)": m,
                "95% CI": f"{lo:.2f} - {hi:.2f}",
                "Median saving (%)": float(np.median(s)),
                f"{target} cheaper (% of scenarios)": 100 * (wide[target] < wide[p] - 1e-6).mean(),
                "Tie (%)": 100 * ((wide[target] - wide[p]).abs() <= 1e-6).mean(),
                f"{target} dearer (%)": 100 * (wide[target] > wide[p] + 1e-6).mean(),
            }
        )
    return pd.DataFrame(out)


def savings_by(df: pd.DataFrame, column: str, target: str = "D", versus: str = "B") -> pd.DataFrame:
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    key = df[df.policy == target].set_index("scenario_id")[column]
    s = 100 * (wide[versus] - wide[target]) / wide[versus]
    out = []
    for k, idx in key.groupby(key).groups.items():
        m, lo, hi = _ci(s.loc[idx].values)
        out.append({column: k, "n": len(idx), f"{target} vs {versus} saving (%)": m, "95% CI": f"{lo:.2f} - {hi:.2f}"})
    return pd.DataFrame(out)


def product_level_savings(df: pd.DataFrame, target: str = "D") -> pd.DataFrame:
    """Saving of ``target`` with 95 % CIs clustered by product.

    Scenarios of the same product share one demand series, so they are not
    independent. Each product's scenarios are averaged first and the CI is a
    t-interval over the product means (n = number of products). Rows: target
    vs A and vs B overall, and vs B by discount type and by shelf-life limit.
    """
    from scipy import stats

    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    info = df[df.policy == target].set_index("scenario_id")
    subsets = [("all scenarios", pd.Series(True, index=info.index))]
    for kind in sorted(info.discount_type.unique()):
        subsets.append((f"{kind} tiers", info.discount_type == kind))
    if "has_shelf_life" in info:
        subsets.append(("shelf-life limit present", info.has_shelf_life.astype(bool)))
        subsets.append(("shelf-life limit absent", ~info.has_shelf_life.astype(bool)))
    rows = []
    for versus in ("A", "B"):
        s = 100 * (wide[versus] - wide[target]) / wide[versus]
        for name, mask in subsets:
            if versus == "A" and name != "all scenarios":
                continue
            sel = s[mask.reindex(s.index).fillna(False).astype(bool)]
            means = sel.groupby(info["product"].reindex(sel.index)).mean()
            n = len(means)
            m = float(means.mean())
            half = float(stats.t.ppf(0.975, n - 1) * means.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            rows.append(
                {
                    "Comparison": f"{target} vs {versus}",
                    "Subset": name,
                    "Products": n,
                    "Scenarios": len(sel),
                    "Mean saving over product means (%)": m,
                    "95% CI low": m - half,
                    "95% CI high": m + half,
                    "Mean saving over scenarios (%)": float(sel.mean()),
                }
            )
    return pd.DataFrame(rows)


def rq3_factors(df: pd.DataFrame, target: str = "D", versus: str = "B") -> pd.DataFrame:
    """Saving of ``target`` over ``versus`` by holding rate, demand variability,
    demand pattern and each constraint, with n and a 95 % CI (RQ3)."""
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    info = df[df.policy == target].set_index("scenario_id")
    s = 100 * (wide[versus] - wide[target]) / wide[versus]
    if info.demand_cv.max() <= 1.0:  # synthetic: noise cv in 0.2-0.8
        cv_levels = pd.cut(info.demand_cv, [0, 0.5, 1.0], labels=["low (<= 0.5)", "high (> 0.5)"])
    else:  # real daily series: split at the median
        med = float(info.demand_cv.median())
        cv_levels = pd.cut(info.demand_cv, [0, med, np.inf], labels=[f"low (<= {med:.2f})", f"high (> {med:.2f})"])
    groups = {
        "Holding rate": pd.cut(info.holding_rate, [0.15, 0.22, 0.29, 0.35], include_lowest=True,
                               labels=["15-22 %", "22-29 %", "29-35 %"]),
        "Demand variability (cv)": cv_levels,
        "Demand pattern": info.demand_class if "demand_class" in info else info.intermittent.map(
            {False: "smooth", True: "intermittent"}),
        "Capacity limit": info.has_capacity.map({False: "absent", True: "present"}),
        "Budget limit": info.has_budget.map({False: "absent", True: "present"}),
        "Shelf-life limit": info.has_shelf_life.map({False: "absent", True: "present"}),
    }
    out = []
    for factor, key in groups.items():
        for level, idx in key.groupby(key, observed=True).groups.items():
            m, lo, hi = _ci(s.loc[idx].values)
            out.append({"Factor": factor, "Level": str(level), "n": len(idx),
                        f"{target} vs {versus} saving (%)": m, "95% CI": f"{lo:.2f} - {hi:.2f}"})
    return pd.DataFrame(out)
