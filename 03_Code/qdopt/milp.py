"""Mixed-integer cross-check of the optimizer with PuLP (final document, Section 4.4).

The order quantity problem is written as a MILP with one binary variable per
price tier (``y_i`` = tier i is used) and one integer quantity per tier
(``q_i``, zero unless the tier is used):

    min  sum_i t_i
    s.t. sum_i y_i = 1
         lo_i * y_i <= q_i <= hi_i * y_i                 (tier range and quantity caps)
         p_i * q_i + K_i * y_i <= B                      (budget, if given)
         t_i >= f_i(k) + (f_i(k+1) - f_i(k)) * (q_i - k) - M_i * (1 - y_i)
                                                         for every integer k in [lo_i, hi_i - 1]

with f_i(Q) = D*p_i + D*(S + K_i)/Q + h*(p_i*Q + K_i)/2 the annual total cost
inside tier i (K_i = 0 for all-units). f_i is convex, so the secants through
consecutive integers are exact at integer Q and the MILP optimum equals the
exact integer optimum. The formulation does not use the closed-form
stationary points of ``optimize()``, which makes it an independent check.
The last tier is cut off at the same safe upper bound as ``brute_force``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .optimizer import Constraints, CostParameters, InfeasibleOrderError
from .schedule import PriceSchedule


@dataclass(frozen=True)
class MilpResult:
    quantity: int
    total_cost: float
    tier_index: int
    status: str


def _upper_bound(schedule: PriceSchedule, params: CostParameters) -> int:
    D, S, h = params.annual_demand, params.ordering_cost, params.holding_rate
    largest_star = max(
        math.sqrt(2.0 * D * (S + schedule.fixed_component(t.index)) / (h * t.unit_price)) for t in schedule.tiers
    )
    return 2 * max(schedule.breaks[-1].min_qty, math.ceil(largest_star)) + 10


def solve_milp(schedule: PriceSchedule, params: CostParameters, constraints: Constraints | None = None) -> MilpResult:
    import pulp

    D, S, h = params.annual_demand, params.ordering_cost, params.holding_rate
    U = _upper_bound(schedule, params)
    caps = constraints.quantity_caps(params) if constraints is not None else {}
    budget = constraints.budget if constraints is not None else None

    prob = pulp.LpProblem("order_quantity", pulp.LpMinimize)
    y, q, t, f_of = {}, {}, {}, {}
    for tier in schedule.tiers:
        i = tier.index
        p = tier.unit_price
        K = schedule.fixed_component(i)
        lo = tier.lower
        hi = U if tier.upper is None else min(tier.upper, U)
        for cap in caps.values():
            hi = min(hi, cap)
        if budget is not None:
            hi = min(hi, int(math.floor((budget - K) / p + 1e-9)))
        if hi < lo:
            continue

        def f(Q, p=p, K=K):
            return D * p + D * (S + K) / Q + h * (p * Q + K) / 2

        y[i] = pulp.LpVariable(f"y_{i}", cat="Binary")
        q[i] = pulp.LpVariable(f"q_{i}", lowBound=0, upBound=hi, cat="Integer")
        t[i] = pulp.LpVariable(f"t_{i}", lowBound=0)
        f_of[i] = f
        prob += q[i] >= lo * y[i]
        prob += q[i] <= hi * y[i]
        if budget is not None:
            prob += p * q[i] + K * y[i] <= budget
        if hi == lo:
            prob += t[i] >= f(lo) * y[i]
            continue
        cuts = [(f(k), f(k + 1) - f(k), k) for k in range(lo, hi)]
        M = max(fk - slope * k for fk, slope, k in cuts) + 1.0
        for fk, slope, k in cuts:
            prob += t[i] >= fk + slope * (q[i] - k) - M * (1 - y[i])

    if not y:
        raise InfeasibleOrderError("no order quantity satisfies the constraints")
    prob += pulp.lpSum(t.values())
    prob += pulp.lpSum(y.values()) == 1
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    name = pulp.LpStatus[status]
    if name != "Optimal":
        raise InfeasibleOrderError(f"MILP status {name}")
    i_best = max(y, key=lambda i: y[i].value() or 0)
    qty = int(round(q[i_best].value()))
    return MilpResult(quantity=qty, total_cost=f_of[i_best](qty), tier_index=i_best, status=name)
