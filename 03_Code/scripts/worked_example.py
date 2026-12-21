"""Reproduce the worked example from the Final Project Document.

Run from the 03_Code folder:
    python scripts/worked_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdopt import Constraints, CostParameters, PriceSchedule, brute_force, eoq, optimize, total_cost  # noqa: E402

PARAMS = CostParameters(annual_demand=1200, ordering_cost=50, holding_rate=0.20)
PRICES = [(1, 10.00), (100, 9.50), (500, 9.00)]


def show(title, decision):
    d = decision
    print(f"\n{title}")
    print(f"  Recommended Q      : {d.quantity} units (tier price {d.tier_price:.2f})")
    print(f"  Annual total cost  : {d.total_cost:,.2f}")
    print(
        f"    purchase {d.purchase_cost:,.2f} | ordering {d.ordering_cost:,.2f} | holding {d.holding_cost:,.2f}"
    )
    print(f"  Cash per order     : {d.order_value:,.2f}  ({d.orders_per_year:.2f} orders/year)")
    if d.binding_constraints:
        print(f"  Binding constraints: {', '.join(d.binding_constraints)}")


def main():
    au = PriceSchedule(PRICES, "all_units")
    inc = PriceSchedule(PRICES, "incremental")

    print("Inputs: D = 1,200/yr, S = 50, h = 20 %; prices 10.00 (1-99), 9.50 (100-499), 9.00 (500+)")
    print(f"Classic EOQ at 9.50 : {eoq(1200, 50, 0.20, 9.50):.1f} units -> TC(251) = {total_cost(251, au, PARAMS):,.2f}")

    show("All-units, no constraints", optimize(au, PARAMS))
    show("All-units, 3-month shelf life (Q <= 300)", optimize(au, PARAMS, Constraints(shelf_life_years=0.25)))
    show("Incremental, no constraints", optimize(inc, PARAMS))

    check = brute_force(au, PARAMS)
    print(f"\nBrute-force check (all-units): Q = {check.quantity}, TC = {check.total_cost:,.2f}")


if __name__ == "__main__":
    main()
