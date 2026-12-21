"""Recommend an order quantity for a product in Odoo and create a draft RFQ.

Run from the 03_Code folder (Odoo settings: environment variables or config/odoo.local.json):
    python scripts/recommend_order.py --product QD-DEMO --dry-run
    python scripts/recommend_order.py --product QD-DEMO                      # creates a draft RFQ
    python scripts/recommend_order.py --product QD-DEMO --shelf-life-days 90
    python scripts/recommend_order.py --product QD-DEMO --budget 4000
    python scripts/recommend_order.py --product QD-DEMO --discount-type incremental

The RFQ stays in draft ("RFQ"); a buyer confirms it in Odoo. Exit code 2 and a
one-line message when something is wrong (login, missing price lines,
infeasible constraints).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdopt.odoo_client import OdooClient, OdooConfig, OdooError, recommend  # noqa: E402


def main(argv: list[str] | None = None, client: OdooClient | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", required=True, help="internal reference (default_code) or exact name")
    ap.add_argument("--capacity", type=int, help="max units per order (storage)")
    ap.add_argument("--budget", type=float, help="max purchase cost of one order")
    ap.add_argument("--shelf-life-days", type=float, help="shelf life in days: Q <= D * days / 365")
    ap.add_argument("--discount-type", choices=["all_units", "incremental"], default="all_units")
    ap.add_argument("--ordering-cost", type=float, default=50.0, help="S, fixed cost per order (default 50)")
    ap.add_argument("--holding-rate", type=float, default=0.20, help="h, annual holding rate (default 0.20)")
    ap.add_argument("--vendor", help="vendor name (default: the product's first vendor)")
    ap.add_argument("--history-days", type=int, default=365, help="days of confirmed sales used for D (default 365)")
    ap.add_argument("--dry-run", action="store_true", help="print the recommendation only; do not create an RFQ")
    args = ap.parse_args(argv)

    try:
        client = client or OdooClient(OdooConfig.load())
        client.connect()
        rec = recommend(
            client, args.product, ordering_cost=args.ordering_cost, holding_rate=args.holding_rate,
            discount_type=args.discount_type, capacity=args.capacity, budget=args.budget,
            shelf_life_days=args.shelf_life_days, vendor=args.vendor, history_days=args.history_days,
        )
        d = rec.decision
        print(f"Product   : {rec.product.code} {rec.product.name}")
        print(f"Vendor    : {rec.price.vendor_name} (lead time {rec.price.lead_time_days} days)")
        print(f"Recommend : {d.quantity} units at {rec.rfq_unit_price:.2f} (order value {d.order_value:,.2f})")
        print(f"Annual TC : {d.total_cost:,.2f}")
        print(rec.note())
        if args.dry_run:
            print("\nDry run: no RFQ created.")
            return 0
        po = client.create_rfq(rec.price.vendor_id, rec.product, d.quantity, rec.rfq_unit_price, rec.note(),
                               description=f"[{rec.product.code}] {rec.product.name}")
        info = client.read_rfq(po)
        line = info["lines"][0]
        print(f"\nCreated draft RFQ {info['name']} (id {po}, state {info['state']}): "
              f"{line['product_qty']:g} x {line['price_unit']:.2f} = {info.get('amount_untaxed', 0):,.2f} before tax "
              f"({info['amount_total']:,.2f} with the vendor taxes of Odoo). "
              "Review and confirm it in Odoo (Purchase > Requests for Quotation).")
        return 0
    except OdooError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
