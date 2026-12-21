"""Create the Odoo database, install the apps and log the field names (E1, E2).

Run from the 03_Code folder once the container is up (cd odoo && docker compose up -d):
    python scripts/odoo_setup.py                    # database "qdopt" on http://127.0.0.1:8069

* creates the database (no demo data) if it does not exist, with a random
  admin password that is written to config/odoo.local.json (git-ignored);
* installs Purchase, Inventory and Sales;
* checks with fields_get that the fields used by qdopt/odoo_client.py exist
  in this Odoo version and writes outputs/logs/odoo_fields.log.

The master password is the image default ("admin") unless --master-password
is given. All of this is for the local test container only.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import xmlrpc.client
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdopt.odoo_client import LOCAL_CONFIG, OdooClient, OdooConfig, OdooError  # noqa: E402

APPS = ["purchase", "stock", "sale_management"]
# model -> fields that qdopt reads or writes
USED_FIELDS = {
    "product.supplierinfo": ["partner_id", "product_tmpl_id", "product_id", "min_qty", "price", "delay",
                             "date_start", "date_end", "sequence"],
    "purchase.order": ["partner_id", "state", "origin", "notes", "order_line", "amount_total", "name"],
    "purchase.order.line": ["order_id", "product_id", "product_qty", "price_unit", "product_uom", "name"],
    "sale.order": ["partner_id", "state", "date_order", "order_line", "client_order_ref"],
    "sale.order.line": ["order_id", "product_id", "product_uom_qty", "state"],
    "stock.quant": ["product_id", "quantity", "location_id"],
    "product.product": ["default_code", "name", "product_tmpl_id", "uom_id"],
    "product.template": ["default_code", "name", "detailed_type", "purchase_ok", "sale_ok", "list_price",
                         "standard_price", "seller_ids"],
}


def wait_for(url: str, seconds: int = 120) -> dict:
    common = xmlrpc.client.ServerProxy(f"{url}/xmlrpc/2/common")
    t0 = time.time()
    while True:
        try:
            return common.version()
        except OSError:
            if time.time() - t0 > seconds:
                raise SystemExit(f"Odoo is not answering at {url}. Start it with: cd odoo && docker compose up -d")
            time.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8069")
    ap.add_argument("--db", default="qdopt")
    ap.add_argument("--master-password", default="admin")
    ap.add_argument("--log", type=Path, default=ROOT / "outputs" / "logs" / "odoo_fields.log")
    args = ap.parse_args()

    version = wait_for(args.url)
    print(f"Odoo {version.get('server_version')} at {args.url}")

    dbs = xmlrpc.client.ServerProxy(f"{args.url}/xmlrpc/2/db")
    if args.db not in dbs.list():
        pw = secrets.token_urlsafe(16)
        print(f"Creating database '{args.db}' (no demo data); this takes a minute ...")
        dbs.create_database(args.master_password, args.db, False, "en_US", pw, "admin", "")
        LOCAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_CONFIG.write_text(json.dumps({"url": args.url, "db": args.db, "user": "admin", "password": pw}, indent=2),
                                encoding="utf-8")
        print(f"Admin login written to {LOCAL_CONFIG} (git-ignored).")
    else:
        print(f"Database '{args.db}' exists.")

    client = OdooClient(OdooConfig.load())
    client.connect()
    for app in APPS:
        mod = client.call("ir.module.module", "search_read", [["name", "=", app]], fields=["state"])
        if not mod:
            raise OdooError(f"App {app} not available in this Odoo.")
        if mod[0]["state"] != "installed":
            print(f"Installing {app} ...")
            for attempt in range(20):  # Odoo refuses module operations while a scheduled action runs
                try:
                    client.call("ir.module.module", "button_immediate_install", [mod[0]["id"]])
                    break
                except OdooError as e:
                    if "scheduled action" not in str(e) or attempt == 19:
                        raise
                    time.sleep(10)
    # Unit prices with 4 decimals: an incremental order is priced at its average unit cost P(Q)/Q,
    # which Odoo's default 2 decimals would round (682 x 9.44 = 6,438.08 instead of 6,437.00).
    prec = client.call("decimal.precision", "search", [["name", "=", "Product Price"]])
    client.call("decimal.precision", "write", prec, {"digits": 4})
    installed = client.call("ir.module.module", "search_read", [["name", "in", APPS]], fields=["name", "state", "installed_version"])

    lines = [f"# Odoo field check, {datetime.now().isoformat(timespec='seconds')}",
             f"# server_version: {client.server_version}, database: {args.db}", ""]
    lines += [f"app {m['name']}: {m['state']} {m.get('installed_version') or ''}" for m in installed]
    ok = True
    for model, used in USED_FIELDS.items():
        fields = client.fields(model)
        lines.append(f"\n[{model}]  {len(fields)} fields")
        for f in used:
            if f in fields:
                fd = fields[f]
                rel = f" -> {fd['relation']}" if fd.get("relation") else ""
                lines.append(f"  OK       {f:<18} {fd['type']}{rel}  ({fd['string']})")
            else:
                ok = False
                lines.append(f"  MISSING  {f}")
    lines.append("\nAll fields used by qdopt exist." if ok else "\nSOME FIELDS ARE MISSING: adapt qdopt/odoo_client.py.")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
