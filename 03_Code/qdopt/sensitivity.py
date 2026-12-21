"""One-factor-at-a-time sensitivity analysis (final document, Section 6.4; RQ3).

Every run uses the same calibrated scenarios (same products, seeds, demand
paths and constraints) and sets **one** factor to the same value in every
scenario; all other factors keep their random scenario values. For each level
the table reports the saving of policy D over classic EOQ (B) and over static
min/max (A), and how often D actually orders at a discounted price.

Factors and levels (``FACTORS``):

* ``S``               fixed ordering cost per order
* ``h``               annual holding rate
* ``max_discount``    deepest discount; every tier's discount is scaled so the
                      deepest one equals the level (tier positions unchanged)
* ``break_multiple``  position of the deepest price break as a multiple of the
                      classic EOQ; all breaks are scaled by the same factor
* ``lead_time``       supplier lead time in days
* ``penalty``         lost-sale penalty as a multiple of the list price
* ``cover_days``      policy A's stock cover above the reorder point (days)
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .experiment import _ci, run_experiment
from .optimizer import eoq
from .schedule import PriceSchedule

FACTORS: dict[str, list[float]] = {
    "S": [10, 25, 50, 100, 200, 400],
    "h": [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
    "max_discount": [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30],
    "break_multiple": [0.5, 1, 1.5, 2, 3, 5, 8],
    "lead_time": [1, 3, 7, 14, 21, 28],
    "penalty": [1.0, 1.2, 1.5, 2.0, 3.0],
    "cover_days": [7, 15, 30, 60, 90],
}
FACTOR_LABELS = {
    "S": "Ordering cost S",
    "h": "Holding rate h",
    "max_discount": "Deepest discount",
    "break_multiple": "Deepest break / classic EOQ",
    "lead_time": "Lead time (days)",
    "penalty": "Lost-sale penalty (x list price)",
    "cover_days": "Policy A cover (days)",
}


def scale_discounts(schedule: PriceSchedule, depth: float) -> PriceSchedule:
    """Same tiers, discounts scaled so that the deepest one equals ``depth``."""
    base = schedule.base_price
    deepest = 1 - schedule.breaks[-1].unit_price / base
    pairs = [(1, base)]
    for b in schedule.breaks[1:]:
        d = (1 - b.unit_price / base) / deepest * depth if deepest > 0 else depth
        pairs.append((b.min_qty, round(base * (1 - d), 4)))
    return PriceSchedule(pairs, schedule.discount_type.value)


def move_breaks(schedule: PriceSchedule, target_last: float) -> PriceSchedule:
    """Same prices, break quantities scaled so the deepest break is at ``target_last``."""
    breaks = schedule.breaks[1:]
    factor = target_last / breaks[-1].min_qty
    pairs = [(1, schedule.base_price)]
    last = 1
    for b in breaks:
        q = max(last + 1, int(round(b.min_qty * factor)))
        pairs.append((q, b.unit_price))
        last = q
    return PriceSchedule(pairs, schedule.discount_type.value)


def transform_for(factor: str, level: float):
    """A scenario -> scenario function that sets one factor (None for cover_days)."""
    if factor == "cover_days":
        return None

    def f(sc):
        if factor == "S":
            return replace(sc, ordering_cost=float(level))
        if factor == "h":
            return replace(sc, holding_rate=float(level))
        if factor == "lead_time":
            return replace(sc, lead_time_days=int(level))
        if factor == "penalty":
            return replace(sc, lost_sale_penalty=float(level) * sc.schedule.base_price)
        if factor == "max_discount":
            return replace(sc, schedule=scale_discounts(sc.schedule, float(level)))
        if factor == "break_multiple":
            q_eoq = eoq(sc.profile.mean_daily * 365, sc.ordering_cost, sc.holding_rate, sc.schedule.base_price)
            return replace(sc, schedule=move_breaks(sc.schedule, max(2.0, level * q_eoq)))
        raise ValueError(f"unknown factor {factor!r}")

    return f


def summarize(df: pd.DataFrame) -> dict:
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    d = df[df.policy == "D"].set_index("scenario_id")
    s_b = 100 * (wide.B - wide.D) / wide.B
    s_a = 100 * (wide.A - wide.D) / wide.A
    s_cb = 100 * (wide.B - wide.C) / wide.B
    mb, lb, hb = _ci(s_b.values)
    ma, la, ha = _ci(s_a.values)
    mc, lc, hc = _ci(s_cb.values)
    takes = (d.order_qty >= d.first_break).mean()
    return {
        "n": len(wide),
        "D vs B saving (%)": mb, "D vs B CI low": lb, "D vs B CI high": hb,
        "D cheaper than B (%)": 100 * (wide.D < wide.B - 1e-6).mean(),
        "D dearer than B (%)": 100 * (wide.D > wide.B + 1e-6).mean(),
        "D vs A saving (%)": ma, "D vs A CI low": la, "D vs A CI high": ha,
        "C vs B saving (%)": mc, "C vs B CI low": lc, "C vs B CI high": hc,
        "D orders at a discount (%)": 100 * takes,
    }


def run_sensitivity(generators: dict, n_scenarios: int, seed: int = 2026, base_cover_days: float = 30,
                    factors: dict | None = None, progress=None) -> pd.DataFrame:
    rows = []
    for factor, levels in (factors or FACTORS).items():
        for level in levels:
            cover = float(level) if factor == "cover_days" else base_cover_days
            df = run_experiment(n_scenarios, seed, cover, generators=generators, transform=transform_for(factor, level))
            rows.append({"factor": factor, "factor_label": FACTOR_LABELS[factor], "level": level, **summarize(df)})
            if progress:
                progress(rows[-1])
    return pd.DataFrame(rows)
