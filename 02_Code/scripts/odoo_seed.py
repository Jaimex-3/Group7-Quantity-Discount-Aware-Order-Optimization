"""Load sample data into Odoo over XML-RPC (E3). Safe to run again: nothing is duplicated.

Run from the 02_Code folder after scripts/odoo_setup.py and scripts/prepare_data.py:
    python scripts/odoo_seed.py

Creates
* vendor "Group 7 Demo Supplier";
* QD-DEMO, the worked-example product of the project document: price lines
  10.00 from 1, 9.50 from 100, 9.00 from 500 units (lead time 7 days) and
  12 monthly confirmed sales orders of 100 units (annual demand 1,200);
* QD-NOPRICE, a product without price lines (error case);
* four Online Retail II products from the calibrated experiment with the
  price tiers of their first calibrated scenario (seed 2026, all-units), and
  their calibration-period sales (Dec 2009 - May 2011) as one confirmed
  sales order per week.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from qdopt.experiment import calibrated_scenario  # noqa: E402
from qdopt.odoo_client import OdooClient, OdooConfig  # noqa: E402
from run_simulation import load_generators  # noqa: E402

VENDOR = "Group 7 Demo Supplier"
CUSTOMER = "Online Retail II customers (weekly total)"
DEMO_CUSTOMER = "Demo customer"
ORII_PRODUCTS = ["85123A", "21212", "22197", "22048"]  # 2 erratic, 1 lumpy, 1 intermittent
SEED = 2026


def get_or_create(client: OdooClient, model: str, domain: list, values: dict) -> tuple[int, bool]:
    ids = client.call(model, "search", domain, limit=1)
    if ids:
        return ids[0], False
    return client.call(model, "create", values), True


def ensure_product(client, code, name, tiers, vendor_id, lead_time, list_price):
    pid = client.call("product.product", "search", [["default_code", "=", code]], limit=1)
    if pid:
        print(f"  product {code} exists")
        return pid[0]
    seller_ids = [[0, 0, {"partner_id": vendor_id, "min_qty": q, "price": p, "delay": lead_time}] for q, p in tiers]
    tmpl = client.call("product.template", "create", {
        "name": name, "default_code": code, "detailed_type": "product", "purchase_ok": True, "sale_ok": True,
        "list_price": list_price, "standard_price": tiers[0][1] if tiers else list_price, "seller_ids": seller_ids,
    })
    pid = client.call("product.product", "search", [["product_tmpl_id", "=", tmpl]], limit=1)[0]
    print(f"  product {code} created with {len(tiers)} price lines")
    return pid


def ensure_sale(client, ref, partner_id, when: date, lines: list[tuple[int, float]]) -> bool:
    if client.call("sale.order", "search", [["client_order_ref", "=", ref]], limit=1):
        return False
    so = client.call("sale.order", "create", {
        "partner_id": partner_id, "client_order_ref": ref,
        "order_line": [[0, 0, {"product_id": pid, "product_uom_qty": q}] for pid, q in lines],
    })
    client.call("sale.order", "action_confirm", [so])
    # confirming sets the order date to now; put the historical date back
    client.call("sale.order", "write", [so], {"date_order": f"{when.isoformat()} 12:00:00"})
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    args = ap.parse_args()

    client = OdooClient(OdooConfig.load())
    client.connect()
    vendor, new = get_or_create(client, "res.partner", [["name", "=", VENDOR]],
                                {"name": VENDOR, "is_company": True, "supplier_rank": 1})
    print(f"Vendor {VENDOR}: {'created' if new else 'exists'} (id {vendor})")
    customer, _ = get_or_create(client, "res.partner", [["name", "=", CUSTOMER]], {"name": CUSTOMER, "is_company": True})
    demo_customer, _ = get_or_create(client, "res.partner", [["name", "=", DEMO_CUSTOMER]], {"name": DEMO_CUSTOMER})

    print("Products")
    demo = ensure_product(client, "QD-DEMO", "Worked example product", [(1, 10.0), (100, 9.5), (500, 9.0)], vendor, 7, 14.0)
    ensure_product(client, "QD-NOPRICE", "Product without price lines", [], vendor, 7, 5.0)

    gens = load_generators(args.data)
    codes = sorted(gens)
    sel = pd.read_csv(args.data / "selected_products.csv", dtype={"StockCode": str}).set_index("StockCode")
    orii = {}
    for code in ORII_PRODUCTS:
        i = codes.index(code)  # scenario i of the calibrated run uses this product, all-units
        sc = calibrated_scenario(i, SEED * 100_000 + i, code, gens[code], "all_units")
        tiers = [(b.min_qty, b.unit_price) for b in sc.schedule.breaks]
        name = str(sel.loc[code, "Description"]).strip().title()
        orii[code] = ensure_product(client, code, name, tiers, vendor, sc.lead_time_days, round(sc.schedule.base_price * 1.6, 2))

    print("Sales orders")
    end = date(2011, 5, 31)
    n = sum(ensure_sale(client, f"QDOPT-DEMO-{k:02d}", demo_customer, end - timedelta(days=30 * k), [(demo, 100)])
            for k in range(12))
    print(f"  QD-DEMO: {n} created (12 monthly orders of 100 units)")

    cal = pd.read_csv(args.data / "daily_calibration.csv", index_col=0, parse_dates=True)
    cal.columns = cal.columns.astype(str)
    weekly = cal[ORII_PRODUCTS].resample("W-MON", label="left", closed="left").sum()
    created = 0
    for week, row in weekly.iterrows():
        lines = [(orii[c], float(row[c])) for c in ORII_PRODUCTS if row[c] > 0]
        if lines:
            created += ensure_sale(client, f"QDOPT-ORII-{week.date().isoformat()}", customer, week.date(), lines)
    print(f"  Online Retail II: {created} weekly orders created ({len(weekly)} weeks)")
    print("Done.")


if __name__ == "__main__":
    main()
