"""Total-cost-minimising order quantity under quantity discounts.

Cost model (per year), with c(Q) the average unit cost of an order of Q:

    TC(Q) = D * c(Q)  +  (D / Q) * S  +  h * c(Q) * Q / 2
            purchase      ordering         holding

    D  annual demand (units / year)
    S  fixed cost per order
    h  annual holding-cost rate (fraction of the unit cost, e.g. 0.20)

Within tier i the purchase cost of one order is linear, P(Q) = p_i*Q + K_i
(K_i = 0 for all-units, K_i >= 0 for incremental), so

    TC_i(Q) = D*p_i + D*(S + K_i)/Q + h*p_i*Q/2 + h*K_i/2

which is convex in Q with stationary point

    Q_i* = sqrt( 2*D*(S + K_i) / (h*p_i) ).

For all-units this is the tier's EOQ; for incremental it is the classic
closed-form stationary point. Because every TC_i is convex, the best
integer Q inside a feasible interval [lo, hi] is floor or ceil of Q_i*
clipped to that interval. Optimising each tier and taking the cheapest
candidate therefore gives the exact integer optimum - the same answer as
exhaustive search (see ``brute_force``), but in O(number of tiers).

Constraints (all optional):
    capacity   Q <= W                      (warehouse space)
    budget     P(Q) <= B                   (cash available for one order)
    shelf life Q <= D * T                  (stock must sell before it expires,
                                            T in years)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .schedule import DiscountType, PriceSchedule

_EPS = 1e-9


class InfeasibleOrderError(ValueError):
    """No order quantity >= 1 satisfies the constraints."""


@dataclass(frozen=True)
class CostParameters:
    annual_demand: float  # D, units per year
    ordering_cost: float  # S, per order
    holding_rate: float  # h, fraction of unit cost per year

    def __post_init__(self) -> None:
        if self.annual_demand <= 0:
            raise ValueError("annual_demand must be positive")
        if self.ordering_cost < 0:
            raise ValueError("ordering_cost must be non-negative")
        if self.holding_rate <= 0:
            raise ValueError("holding_rate must be positive")


@dataclass(frozen=True)
class Constraints:
    capacity: int | None = None  # W, max units per order
    budget: float | None = None  # B, max purchase cost per order
    shelf_life_years: float | None = None  # T, so Q <= D*T

    def quantity_caps(self, params: CostParameters) -> dict[str, int]:
        """Constraints that cap Q directly (independent of price tier)."""
        caps: dict[str, int] = {}
        if self.capacity is not None:
            caps["capacity"] = int(math.floor(self.capacity + _EPS))
        if self.shelf_life_years is not None:
            caps["shelf_life"] = int(math.floor(params.annual_demand * self.shelf_life_years + _EPS))
        return caps

    @property
    def is_empty(self) -> bool:
        return self.capacity is None and self.budget is None and self.shelf_life_years is None


@dataclass(frozen=True)
class Candidate:
    tier_index: int
    quantity: int
    total_cost: float


@dataclass(frozen=True)
class OrderDecision:
    quantity: int
    total_cost: float
    purchase_cost: float  # annual, D * c(Q)
    ordering_cost: float  # annual, (D/Q) * S
    holding_cost: float  # annual, h * c(Q) * Q / 2
    tier_index: int
    tier_price: float
    average_unit_cost: float
    order_value: float  # P(Q), cash for one order
    orders_per_year: float
    discount_type: DiscountType
    # Constraints that rule out the unconstrained optimum (empty if none do).
    binding_constraints: tuple[str, ...] = ()
    candidates: tuple[Candidate, ...] = field(default=(), repr=False)


# --------------------------------------------------------------------------- helpers


def eoq(annual_demand: float, ordering_cost: float, holding_rate: float, unit_price: float) -> float:
    """Classic (continuous) economic order quantity for a single price."""
    return math.sqrt(2.0 * annual_demand * ordering_cost / (holding_rate * unit_price))


def total_cost(q: int, schedule: PriceSchedule, params: CostParameters) -> float:
    """TC(Q) for an integer order quantity."""
    return _cost_breakdown(q, schedule, params)[0]


def _cost_breakdown(q: int, schedule: PriceSchedule, params: CostParameters) -> tuple[float, float, float, float]:
    if q < 1:
        raise ValueError("order quantity must be >= 1")
    D, S, h = params.annual_demand, params.ordering_cost, params.holding_rate
    c = schedule.average_unit_cost(q)
    purchase = D * c
    ordering = D / q * S
    holding = h * c * q / 2.0
    return purchase + ordering + holding, purchase, ordering, holding


def is_feasible(q: int, schedule: PriceSchedule, params: CostParameters, constraints: Constraints | None) -> bool:
    if q < 1:
        return False
    if constraints is None:
        return True
    if any(q > cap for cap in constraints.quantity_caps(params).values()):
        return False
    if constraints.budget is not None and schedule.purchase_cost(q) > constraints.budget + _EPS:
        return False
    return True


def _decision(
    q: int,
    schedule: PriceSchedule,
    params: CostParameters,
    binding: tuple[str, ...] = (),
    candidates: tuple[Candidate, ...] = (),
) -> OrderDecision:
    tc, purchase, ordering, holding = _cost_breakdown(q, schedule, params)
    i = schedule.tier_index(q)
    return OrderDecision(
        quantity=q,
        total_cost=tc,
        purchase_cost=purchase,
        ordering_cost=ordering,
        holding_cost=holding,
        tier_index=i,
        tier_price=schedule.breaks[i].unit_price,
        average_unit_cost=schedule.average_unit_cost(q),
        order_value=schedule.purchase_cost(q),
        orders_per_year=params.annual_demand / q,
        discount_type=schedule.discount_type,
        binding_constraints=binding,
        candidates=candidates,
    )


# --------------------------------------------------------------------------- optimiser


def _tier_limits(
    tier_index: int, schedule: PriceSchedule, params: CostParameters, constraints: Constraints | None
) -> tuple[int, int | None, dict[str, int]]:
    """Feasible integer interval [lo, hi] of one tier and the limits that shaped hi."""
    tier = schedule.tiers[tier_index]
    lo, hi = tier.lower, tier.upper
    limits: dict[str, int] = {}
    if constraints is not None:
        limits.update(constraints.quantity_caps(params))
        if constraints.budget is not None:
            # p_i * Q + K_i <= B  ->  Q <= (B - K_i) / p_i   (valid inside tier i)
            k = schedule.fixed_component(tier_index)
            limits["budget"] = int(math.floor((constraints.budget - k) / tier.unit_price + _EPS))
    for cap in limits.values():
        hi = cap if hi is None else min(hi, cap)
    return lo, hi, limits


def optimize(
    schedule: PriceSchedule, params: CostParameters, constraints: Constraints | None = None
) -> OrderDecision:
    """Exact integer order quantity that minimises TC(Q) subject to constraints."""
    D, S, h = params.annual_demand, params.ordering_cost, params.holding_rate
    candidates: list[Candidate] = []
    best: tuple[float, int] | None = None

    for tier in schedule.tiers:
        lo, hi, _ = _tier_limits(tier.index, schedule, params, constraints)
        if hi is not None and hi < lo:
            continue  # tier unreachable under the constraints
        k = schedule.fixed_component(tier.index)
        q_star = math.sqrt(2.0 * D * (S + k) / (h * tier.unit_price))
        points = {math.floor(q_star), math.ceil(q_star)}
        clipped = set()
        for p in points:
            p = max(lo, p)
            if hi is not None:
                p = min(hi, p)
            clipped.add(int(p))
        for q in sorted(clipped):
            tc = total_cost(q, schedule, params)
            candidates.append(Candidate(tier.index, q, tc))
            if best is None or tc < best[0] - _EPS:
                best = (tc, q)

    if best is None:
        raise InfeasibleOrderError("no order quantity satisfies the constraints")

    q_opt = best[1]
    binding: tuple[str, ...] = ()
    if constraints is not None and not constraints.is_empty:
        # A constraint is "binding" if it rules out the unconstrained optimum,
        # i.e. it is the reason the recommendation differs from it.
        q_free = optimize(schedule, params, None).quantity
        if q_free != q_opt:
            names = []
            for name, cap in constraints.quantity_caps(params).items():
                if q_free > cap:
                    names.append(name)
            if constraints.budget is not None and schedule.purchase_cost(q_free) > constraints.budget + _EPS:
                names.append("budget")
            binding = tuple(sorted(names))
    return _decision(q_opt, schedule, params, binding, tuple(candidates))


def brute_force(
    schedule: PriceSchedule,
    params: CostParameters,
    constraints: Constraints | None = None,
    q_max: int | None = None,
) -> OrderDecision:
    """Reference solver: evaluate every integer Q in [1, q_max].

    Used to verify ``optimize``. The default ``q_max`` is safely beyond any
    possible optimum (TC grows without bound once Q passes the last tier's
    stationary point).
    """
    if q_max is None:
        D, S, h = params.annual_demand, params.ordering_cost, params.holding_rate
        largest_star = max(
            math.sqrt(2.0 * D * (S + schedule.fixed_component(t.index)) / (h * t.unit_price)) for t in schedule.tiers
        )
        q_max = 2 * max(schedule.breaks[-1].min_qty, math.ceil(largest_star)) + 10

    best_q, best_tc = None, math.inf
    for q in range(1, q_max + 1):
        if not is_feasible(q, schedule, params, constraints):
            continue
        tc = total_cost(q, schedule, params)
        if tc < best_tc - _EPS:
            best_q, best_tc = q, tc
    if best_q is None:
        raise InfeasibleOrderError("no order quantity satisfies the constraints")
    return _decision(best_q, schedule, params)
