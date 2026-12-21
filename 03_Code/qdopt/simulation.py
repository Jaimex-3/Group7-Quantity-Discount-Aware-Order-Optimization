"""Daily inventory simulation of the four ordering policies.

Policies (all share the same reorder-point rule, so only *how much* to
order differs):

    A  static min/max     order up to max = ROP + 30 days of mean demand
    B  classic EOQ        Q = EOQ at the undiscounted price (ignores tiers)
    C  discount-aware     Q = optimize(...) without constraints
    D  discount-aware +   Q = optimize(...) with capacity, budget, shelf life
       constraints

Common rule: every day, if inventory position (on hand + on order) is at or
below ROP = mean daily demand * L + z * sd * sqrt(L), an order is placed; it
arrives L days later. Unmet demand is lost and charged a per-unit penalty.
Stock is used first-in-first-out; with a shelf life, units still on hand T
days after receipt expire and are written off.

Planning parameters (mean, sd, annual demand D) are estimated from a
calibration year; the policies are then evaluated on the following year,
which none of them has seen (chronological split, as in the data plan).

Annual total cost = cost of goods used (opening stock + purchases - closing
stock, all at purchase cost; expired stock therefore counts as cost)
+ ordering cost + holding cost + lost-sale penalty.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .demand import generate_demand
from .optimizer import Constraints, CostParameters, InfeasibleOrderError, eoq, optimize
from .scenarios import Scenario

POLICIES = ("A", "B", "C", "D")
POLICY_NAMES = {
    "A": "A  Static min/max",
    "B": "B  Classic EOQ",
    "C": "C  Discount-aware",
    "D": "D  Discount-aware + constraints",
}

SERVICE_Z = 1.65  # ~95 % cycle service level
MINMAX_COVER_DAYS = 30  # policy A default: max = ROP + 30 days of demand
HORIZON_DAYS = 365


@dataclass(frozen=True)
class Plan:
    """Everything a policy decides before the evaluation year starts."""

    mean_daily: float
    sd_daily: float
    annual_demand: float
    safety_stock: float
    reorder_point: float
    order_qty: dict  # policy -> fixed Q (A uses max_level instead)
    max_level: float  # policy A
    caps: dict  # planning limits used for D and for counting violations


@dataclass
class PolicyResult:
    scenario_id: int
    policy: str
    total_cost: float
    goods_cost: float
    ordering_cost: float
    holding_cost: float
    penalty_cost: float
    purchase_spend: float
    discount_captured: float
    avg_on_hand: float
    demand_units: int
    lost_units: int
    expired_units: int
    expired_value: float
    orders: int
    orders_violating: int
    overflow_unit_days: float

    @property
    def stockout_rate(self) -> float:
        return self.lost_units / self.demand_units if self.demand_units else 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["stockout_rate"] = self.stockout_rate
        return d


# --------------------------------------------------------------------------- planning


def make_plan(sc: Scenario, history: np.ndarray, cover_days: float = MINMAX_COVER_DAYS) -> Plan:
    mu = max(float(history.mean()), 1e-6)
    sd = float(history.std(ddof=1))
    D = mu * 365
    L = sc.lead_time_days
    ss = SERVICE_Z * sd * math.sqrt(L)
    rop = mu * L + ss
    params = CostParameters(D, sc.ordering_cost, sc.holding_rate)

    # Planning limits. Stock on hand when an order arrives is about the safety
    # stock, so the room left for the order is W - ss, and an order lasts
    # (Q + ss) / mu days before the last unit is sold.
    caps = {}
    if sc.capacity is not None:
        caps["capacity"] = max(1, int(sc.capacity - ss))
    if sc.budget is not None:
        caps["budget"] = sc.budget
    if sc.shelf_life_days is not None:
        caps["shelf_life"] = max(1, int(mu * sc.shelf_life_days - ss))

    q_b = max(1, round(eoq(D, sc.ordering_cost, sc.holding_rate, sc.schedule.base_price)))
    q_c = optimize(sc.schedule, params).quantity
    cons = Constraints(
        capacity=caps.get("capacity"),
        budget=caps.get("budget"),
        shelf_life_years=caps["shelf_life"] / D if "shelf_life" in caps else None,
    )
    try:
        q_d = optimize(sc.schedule, params, cons).quantity
    except InfeasibleOrderError:  # fall back to EOQ trimmed to the quantity caps
        q_d = max(1, min([q_b] + [int(caps[k]) for k in ("capacity", "shelf_life") if k in caps]))

    return Plan(
        mean_daily=mu,
        sd_daily=sd,
        annual_demand=D,
        safety_stock=ss,
        reorder_point=rop,
        order_qty={"B": q_b, "C": q_c, "D": q_d},
        max_level=rop + cover_days * mu,
        caps=caps,
    )


def _violates(q: int, sc: Scenario, plan: Plan) -> bool:
    caps = plan.caps
    if "capacity" in caps and q > caps["capacity"]:
        return True
    if "shelf_life" in caps and q > caps["shelf_life"]:
        return True
    if "budget" in caps and sc.schedule.purchase_cost(q) > caps["budget"] + 1e-9:
        return True
    return False


# --------------------------------------------------------------------------- simulation


def simulate(sc: Scenario, policy: str, plan: Plan, demand: np.ndarray) -> PolicyResult:
    sched = sc.schedule
    L = sc.lead_time_days
    shelf = sc.shelf_life_days
    h_daily = sc.holding_rate / 365.0
    never = math.inf

    # FIFO lots: [qty, unit_cost, expiry_day]
    start_qty = int(round(plan.reorder_point + 15 * plan.mean_daily))
    base = sched.base_price
    lots = [[start_qty, base, shelf if shelf else never]] if start_qty > 0 else []
    opening_value = start_qty * base
    pipeline: list[tuple[int, int, float]] = []  # (arrival_day, qty, unit_cost)

    purchase = ordering = holding = penalty = discount = 0.0
    lost = expired = orders = violating = 0
    expired_value = overflow = on_hand_sum = 0.0

    for t, d in enumerate(demand):
        # 1. receipts
        if pipeline and pipeline[0][0] == t:
            while pipeline and pipeline[0][0] == t:
                _, q, c = pipeline.pop(0)
                lots.append([q, c, t + shelf if shelf else never])
        # 2. expiry
        if shelf:
            while lots and lots[0][2] <= t:
                q, c, _ = lots.pop(0)
                expired += q
                expired_value += q * c
        # 3. demand, FIFO
        need = int(d)
        while need and lots:
            take = min(need, lots[0][0])
            lots[0][0] -= take
            need -= take
            if lots[0][0] == 0:
                lots.pop(0)
        if need:
            lost += need
            penalty += need * sc.lost_sale_penalty
        # 4. holding cost and capacity
        on_hand = sum(l[0] for l in lots)
        on_hand_sum += on_hand
        holding += h_daily * sum(l[0] * l[1] for l in lots)
        if sc.capacity is not None and on_hand > sc.capacity:
            overflow += on_hand - sc.capacity
        # 5. review
        position = on_hand + sum(p[1] for p in pipeline)
        if position <= plan.reorder_point:
            if policy == "A":
                q = int(math.ceil(plan.max_level - position))
            else:
                q = plan.order_qty[policy]
            if q >= 1:
                cost = sched.purchase_cost(q)
                purchase += cost
                discount += base * q - cost
                ordering += sc.ordering_cost
                orders += 1
                violating += _violates(q, sc, plan)
                # placed at the end of day t; L full days later it is on the
                # shelf at the start of day t + L + 1
                pipeline.append((t + L + 1, q, cost / q))

    closing_value = sum(l[0] * l[1] for l in lots) + sum(p[1] * p[2] for p in pipeline)
    goods = opening_value + purchase - closing_value
    total = goods + ordering + holding + penalty
    return PolicyResult(
        scenario_id=sc.scenario_id,
        policy=policy,
        total_cost=total,
        goods_cost=goods,
        ordering_cost=ordering,
        holding_cost=holding,
        penalty_cost=penalty,
        purchase_spend=purchase,
        discount_captured=discount,
        avg_on_hand=on_hand_sum / len(demand),
        demand_units=int(demand.sum()),
        lost_units=lost,
        expired_units=expired,
        expired_value=expired_value,
        orders=orders,
        orders_violating=violating,
        overflow_unit_days=overflow,
    )


def run_scenario(
    sc: Scenario,
    cover_days: float = MINMAX_COVER_DAYS,
    generator=None,
    history: np.ndarray | None = None,
    future: np.ndarray | None = None,
) -> tuple[Plan, list[PolicyResult]]:
    """Plan on a calibration history, evaluate all four policies on the same new demand.

    * synthetic (default): both years come from ``sc.profile``;
    * calibrated (``generator`` given): plan on the product's real calibration
      series, evaluate on a 365-day path from the calibrated generator;
    * explicit ``history`` and ``future`` (e.g. the held-out real demand).
    """
    rng = np.random.default_rng(sc.seed + 1_000_003)
    if future is not None:
        if history is None:
            raise ValueError("history is required with future")
    elif generator is not None:
        history = generator.series if history is None else history
        future = generator.generate(HORIZON_DAYS, rng)
    else:
        history = generate_demand(sc.profile, HORIZON_DAYS, rng, start_day=0)
        future = generate_demand(sc.profile, HORIZON_DAYS, rng, start_day=HORIZON_DAYS)
    plan = make_plan(sc, np.asarray(history), cover_days)
    future = np.asarray(future, dtype=np.int64)
    return plan, [simulate(sc, p, plan, future) for p in POLICIES]
