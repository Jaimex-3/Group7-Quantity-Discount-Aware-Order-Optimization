"""Random but realistic test scenarios for the policy comparison.

Ranges follow the Final Project Document's data plan: 2-4 price tiers with
2-20 % total discount, holding rate h in 15-35 %. Price breaks are placed
relative to the item's classic EOQ (0.3x - 5x) so that some discounts are
worth taking and some are not (RQ3). Each constraint (capacity, budget,
shelf life) is present in about half of the scenarios.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .demand import DemandProfile
from .optimizer import eoq
from .schedule import PriceSchedule


@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    seed: int
    profile: DemandProfile
    schedule: PriceSchedule
    ordering_cost: float  # S
    holding_rate: float  # h
    lead_time_days: int  # L
    lost_sale_penalty: float  # per unit of unmet demand
    capacity: int | None  # W, max units on hand
    budget: float | None  # B, max cash per order
    shelf_life_days: int | None  # T, days from receipt until expiry
    product: str | None = None  # stock code when demand comes from the calibrated generator
    demand_class: str | None = None  # Syntetos class of that product

    @property
    def discount_type(self) -> str:
        return self.schedule.discount_type.value

    @property
    def max_discount(self) -> float:
        return 1 - self.schedule.breaks[-1].unit_price / self.schedule.base_price


def random_scenario(
    scenario_id: int,
    seed: int,
    discount_type: str | None = None,
    profile: DemandProfile | None = None,
    daily_sd: float | None = None,
    product: str | None = None,
    demand_class: str | None = None,
) -> Scenario:
    """Random prices, costs and constraints (Table 3 ranges).

    With ``profile`` (and ``daily_sd``) the demand level comes from a real
    product (calibrated scenarios); the synthetic profile is still drawn first,
    so the random stream, and every synthetic scenario, stays the same.
    """
    rng = np.random.default_rng(seed)

    intermittent = rng.random() < 0.3
    synthetic_profile = DemandProfile(
        mean_daily=float(np.exp(rng.uniform(np.log(0.5), np.log(40)))),
        cv=float(rng.uniform(0.2, 0.8)),
        weekly_amplitude=float(rng.uniform(0.0, 0.4)),
        yearly_amplitude=float(rng.uniform(0.0, 0.4)),
        zero_day_prob=float(rng.uniform(0.4, 0.8)) if intermittent else float(rng.uniform(0.0, 0.1)),
        weekly_phase=float(rng.uniform(0, 2 * np.pi)),
        yearly_phase=float(rng.uniform(0, 2 * np.pi)),
    )
    synthetic = profile is None
    if synthetic:
        profile = synthetic_profile
    annual_demand = profile.mean_daily * 365

    base_price = round(float(rng.uniform(2, 50)), 2)
    S = float(rng.uniform(20, 200))
    h = float(rng.uniform(0.15, 0.35))
    q_eoq = eoq(annual_demand, S, h, base_price)

    # Price breaks: 1-3 discount tiers at 0.3x - 5x the classic EOQ.
    n_breaks = int(rng.integers(1, 4))
    multipliers = np.sort(rng.uniform(0.3, 5.0, n_breaks))
    min_qtys = sorted({max(2, int(round(m * q_eoq))) for m in multipliers})
    total_discount = float(rng.uniform(0.02, 0.20))
    steps = np.sort(rng.uniform(0.25, 1.0, len(min_qtys)))
    steps[-1] = 1.0
    pairs = [(1, base_price)] + [(q, round(base_price * (1 - total_discount * s), 4)) for q, s in zip(min_qtys, steps)]
    kind = discount_type or ("all_units" if rng.random() < 0.5 else "incremental")
    schedule = PriceSchedule(pairs, kind)

    lead_time = int(rng.integers(3, 15))
    if synthetic or daily_sd is None:
        daily_sd = profile.mean_daily * (0.5 + profile.cv)  # rough, for sizing only
    safety = 1.65 * daily_sd * math.sqrt(lead_time)
    biggest_break = schedule.breaks[-1].min_qty

    def maybe(p=0.5):
        return rng.random() < p

    capacity = int(safety + rng.uniform(0.8, 1.5) * max(q_eoq, biggest_break)) if maybe() else None
    budget = float(rng.uniform(0.8, 1.5) * base_price * max(q_eoq, biggest_break)) if maybe() else None
    shelf_life = None
    if maybe():
        cover_days = max(q_eoq, biggest_break) / profile.mean_daily
        shelf_life = int(max(lead_time + 7, rng.uniform(0.8, 1.6) * cover_days + safety / profile.mean_daily))

    return Scenario(
        scenario_id=scenario_id,
        seed=seed,
        profile=profile,
        schedule=schedule,
        ordering_cost=S,
        holding_rate=h,
        lead_time_days=lead_time,
        # Revenue is not modelled and a lost unit is never bought, so
        # the penalty must exceed the unit price; otherwise a stockout lowers cost.
        lost_sale_penalty=float(rng.uniform(1.2, 2.0)) * base_price,
        capacity=capacity,
        budget=budget,
        shelf_life_days=shelf_life,
        product=product,
        demand_class=demand_class,
    )
