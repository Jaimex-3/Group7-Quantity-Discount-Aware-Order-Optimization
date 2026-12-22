"""End-to-end scenarios against the running Odoo (E7); log in outputs/logs/odoo_e2e.log.

Run from the 02_Code folder after odoo_setup.py and odoo_seed.py:
    python scripts/odoo_e2e.py              # scenarios 1-5 and 7 (creates draft RFQs)
    python scripts/odoo_e2e.py --check-approval PO_NAME
                                            # scenario 6: after the buyer confirmed PO_NAME in Odoo
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recommend_order  # noqa: E402
from qdopt.odoo_client import OdooClient, OdooConfig, OdooError  # noqa: E402

LOG = ROOT / "outputs" / "logs" / "odoo_e2e.log"

SCENARIOS = [
    ("1 worked example, no constraints (expect 500 at 9.00)", ["--product", "QD-DEMO"], 0),
    ("2 shelf life 90 days (expect 251 at 9.50)", ["--product", "QD-DEMO", "--shelf-life-days", "90"], 0),
    ("3 budget 4,000 (expect 251)", ["--product", "QD-DEMO", "--budget", "4000"], 0),
    ("4 incremental tiers from incremental_tiers.json (expect 682)", ["--product", "QD-DEMO", "--discount-type", "incremental"], 0),
    ("5 Online Retail II product 85123A", ["--product", "85123A"], 0),
    ("7a product without price lines", ["--product", "QD-NOPRICE"], 2),
    ("7b budget below the price of one unit", ["--product", "QD-DEMO", "--budget", "5"], 2),
]


def log(text: str) -> None:
    print(text)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def run(title, argv, expected_code) -> bool:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = recommend_order.main(argv)
    ok = code == expected_code
    log(f"\n=== Scenario {title}\n$ python scripts/recommend_order.py {' '.join(argv)}")
    log((out.getvalue() + err.getvalue()).rstrip())
    log(f"--> exit code {code} (expected {expected_code}): {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-approval", metavar="PO_NAME")
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = OdooConfig.load()
    client = OdooClient(cfg)
    client.connect()

    if args.check_approval:
        po = client.call("purchase.order", "search_read", [["name", "=", args.check_approval]],
                         fields=["name", "state", "amount_total", "origin", "date_approve"])
        ok = bool(po) and po[0]["state"] == "purchase"
        log(f"\n=== Scenario 6 buyer approval in the Odoo UI ({datetime.now().isoformat(timespec='seconds')})")
        log(f"{po[0] if po else 'not found'}")
        log(f"--> state {po[0]['state'] if po else '-'} (expected 'purchase' = Purchase Order): {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)

    log(f"# Odoo end-to-end run {datetime.now().isoformat(timespec='seconds')}, Odoo {client.server_version}, "
        f"{cfg.url}, database {cfg.db}")
    results = [run(*s) for s in SCENARIOS]

    log("\n=== Scenario 7c wrong password")
    try:
        OdooClient(OdooConfig(cfg.url, cfg.db, cfg.user, "wrong-password")).connect()
        log("--> connected with a wrong password: FAIL")
        results.append(False)
    except OdooError as e:
        log(f"ERROR: {e}\n--> clear message, no crash: PASS")
        results.append(True)

    rfqs = client.call("purchase.order", "search_read", [["origin", "=", "qdopt recommendation"]],
                       fields=["name", "state", "amount_untaxed"], order="id")
    log("\nRFQs created by qdopt (all must be draft):")
    for r in rfqs:
        log(f"  {r['name']}  state={r['state']}  untaxed={r['amount_untaxed']:,.2f}")
    log(f"\n{sum(results)} of {len(results)} scenarios passed.")


if __name__ == "__main__":
    main()
