"""Odoo integration without Odoo: the XML-RPC API is replaced by tests/fake_odoo.py."""

import json
import sys
from pathlib import Path

import pytest

from qdopt.odoo_client import OdooClient, OdooConfig, OdooError, recommend

sys.path.insert(0, str(Path(__file__).parent))
from fake_odoo import FakeOdoo, seeded  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recommend_order  # noqa: E402

TIERS = ROOT / "config" / "incremental_tiers.json"


def client_for(odoo: FakeOdoo, secret: str = "secret") -> OdooClient:
    c = OdooClient(OdooConfig("http://fake:8069", "qdopt", "admin", secret), proxy_factory=odoo.proxy)
    c.connect()
    return c


@pytest.fixture
def odoo():
    return seeded()


@pytest.fixture
def client(odoo):
    return client_for(odoo)


# --------------------------------------------------------------------------- settings


def test_config_from_environment_wins_over_file(tmp_path):
    f = tmp_path / "odoo.local.json"
    f.write_text(json.dumps({"url": "http://file", "db": "fdb", "user": "fu", "password": "fp"}))
    cfg = OdooConfig.load(f, env={"ODOO_URL": "http://env/", "ODOO_API_KEY": "k"})
    assert cfg.url == "http://env" and cfg.secret == "k"  # trailing slash removed
    assert cfg.db == "fdb" and cfg.user == "fu"
    assert "k" not in repr(cfg)  # the secret is not printed


def test_config_missing_values_named(tmp_path):
    with pytest.raises(OdooError, match="ODOO_DB, ODOO_USER, ODOO_API_KEY"):
        OdooConfig.load(tmp_path / "none.json", env={"ODOO_URL": "http://x"})


# --------------------------------------------------------------------------- connection


def test_wrong_password_gives_clear_message(odoo):
    with pytest.raises(OdooError, match="Login failed for user 'admin'"):
        client_for(odoo, secret="wrong")


def test_unreachable_server(odoo):
    odoo.unreachable = True
    with pytest.raises(OdooError, match="Cannot reach Odoo"):
        client_for(odoo)


def test_unknown_database(odoo):
    c = OdooClient(OdooConfig("http://fake", "nodb", "admin", "secret"), proxy_factory=odoo.proxy)
    with pytest.raises(OdooError, match="does not exist"):
        c.connect()


def test_fault_is_wrapped(client):
    with pytest.raises(OdooError, match=r"res\.partner\.unlink"):
        client.call("res.partner", "unlink", [1])


def test_call_connects_lazily(odoo):
    c = OdooClient(OdooConfig("http://fake", "qdopt", "admin", "secret"), proxy_factory=odoo.proxy)
    assert c.call("res.partner", "search", [["name", "=", "Other Supplier"]]) == [2]
    assert c.uid == 2
    assert "name" in c.fields("res.partner")


# --------------------------------------------------------------------------- reading


def test_find_product_by_code_and_name(client):
    assert client.find_product("QD-DEMO").code == "QD-DEMO"
    assert client.find_product("Worked example product").code == "QD-DEMO"
    with pytest.raises(OdooError, match="not found"):
        client.find_product("NOPE")


def test_find_product_ambiguous(odoo, client):
    odoo.add("product.product", name="Twin", default_code="TW", product_tmpl_id=1)
    odoo.add("product.product", name="Twin", default_code="TW", product_tmpl_id=1)
    with pytest.raises(OdooError, match="More than one"):
        client.find_product("TW")


def test_price_lines_become_all_units_schedule(client):
    p = client.find_product("QD-DEMO")
    info = client.price_info(p)
    assert [(b.min_qty, b.unit_price) for b in info.schedule.breaks] == [(1, 10.0), (100, 9.5), (500, 9.0)]
    assert info.vendor_name == "Group 7 Demo Supplier" and info.lead_time_days == 7
    # the expired line (1,000 units at 1.00) is ignored
    other = client.price_info(p, vendor="Other Supplier")
    assert [(b.min_qty, b.unit_price) for b in other.schedule.breaks] == [(1, 9.9)]
    with pytest.raises(OdooError, match="has no price lines"):
        client.price_info(p, vendor="Nobody")


def test_price_info_errors(client):
    with pytest.raises(OdooError, match="no vendor price lines"):
        client.price_info(client.find_product("QD-NOPRICE"))
    with pytest.raises(OdooError, match="start at quantity 10"):
        client.price_info(client.find_product("QD-LATE"))
    with pytest.raises(OdooError, match="Unknown discount type"):
        client.price_info(client.find_product("QD-DEMO"), "volume")


def test_incremental_tiers_from_file(client, tmp_path):
    p = client.find_product("QD-DEMO")
    info = client.price_info(p, "incremental", tiers_file=TIERS)
    assert info.schedule.discount_type.value == "incremental"
    assert info.source == "incremental_tiers.json"
    with pytest.raises(OdooError, match="missing"):
        client.price_info(p, "incremental", tiers_file=tmp_path / "none.json")
    empty = tmp_path / "t.json"
    empty.write_text("{}")
    with pytest.raises(OdooError, match="No incremental tiers"):
        client.price_info(p, "incremental", tiers_file=empty)


def test_non_increasing_prices_are_cleaned(odoo, client):
    t = odoo.add("product.template", name="Odd", default_code="ODD")
    odoo.add("product.product", name="Odd", default_code="ODD", product_tmpl_id=t)
    for q, price in [(0, 5.0), (50, 5.5), (100, 4.0)]:  # min qty 0 means "from 1"; 5.5 at 50 is never used
        odoo.add("product.supplierinfo", partner_id=1, product_tmpl_id=t, product_id=False, min_qty=q, price=price,
                 delay=1, date_start=False, date_end=False, sequence=1)
    info = client.price_info(client.find_product("ODD"))
    assert [(b.min_qty, b.unit_price) for b in info.schedule.breaks] == [(1, 5.0), (100, 4.0)]


def test_demand_from_confirmed_sales(client):
    d = client.demand(client.find_product("QD-DEMO"))
    assert d.annual_demand == pytest.approx(1200)  # draft and old orders excluded
    assert d.orders == 12 and str(d.date_to) == "2011-05-31"
    with pytest.raises(OdooError, match="No confirmed sales"):
        client.demand(client.find_product("QD-NOSALE"))


def test_demand_window_without_sales(client):
    from datetime import date

    with pytest.raises(OdooError, match="No sales of"):
        client.demand(client.find_product("QD-DEMO"), days=30, as_of=date(2005, 1, 1))


def test_on_hand_counts_internal_locations_only(client):
    assert client.on_hand(client.find_product("QD-DEMO")) == 40.0


# --------------------------------------------------------------------------- end-to-end scenarios (E7)


@pytest.mark.parametrize(
    "kwargs, qty, price",
    [
        ({}, 500, 9.00),                                   # 1. no constraints
        ({"shelf_life_days": 90}, 251, 9.50),              # 2. shelf life 90 days
        ({"budget": 4000}, 251, 9.50),                     # 3. budget 4,000
        ({"discount_type": "incremental"}, 682, None),     # 4. incremental tiers
    ],
)
def test_recommendation_and_draft_rfq(odoo, client, kwargs, qty, price):
    rec = recommend(client, "QD-DEMO", tiers_file=TIERS, **kwargs)
    assert rec.decision.quantity == qty
    if price is not None:
        assert rec.rfq_unit_price == price
    else:  # incremental: average unit cost, so that qty x price = P(Q)
        assert rec.rfq_unit_price == pytest.approx(rec.decision.order_value / qty, abs=1e-4)
    po = client.create_rfq(rec.price.vendor_id, rec.product, rec.decision.quantity, rec.rfq_unit_price, rec.note())
    info = client.read_rfq(po)
    assert info["state"] == "draft"  # never confirmed automatically
    assert info["lines"][0]["product_qty"] == qty
    assert ("purchase.order", "button_confirm") not in odoo.calls
    assert "Q = %d units" % qty in rec.note()


def test_note_mentions_inputs_and_binding_constraint(client):
    rec = recommend(client, "QD-DEMO", shelf_life_days=90, capacity=1000, budget=10000)
    note = rec.note()
    assert "D = 1,200.0" in note and "S = 50" in note and "h = 20%" in note
    assert "Binding constraints: shelf_life" in note
    assert "capacity 1000 units" in note and "budget 10,000.00" in note
    assert "Stock on hand when recommended: 40" in note


def test_budget_below_one_unit_is_reported(client):
    with pytest.raises(OdooError, match="does not cover one unit"):
        recommend(client, "QD-DEMO", budget=5)


def test_capacity_below_one_unit_is_reported(client):
    with pytest.raises(OdooError, match="less than one unit"):
        recommend(client, "QD-DEMO", capacity=0)


# --------------------------------------------------------------------------- command line


def test_cli_dry_run_creates_nothing(odoo, client, capsys):
    assert recommend_order.main(["--product", "QD-DEMO", "--dry-run"], client=client) == 0
    out = capsys.readouterr().out
    assert "Recommend : 500 units at 9.00" in out and "Dry run" in out
    assert "purchase.order" not in odoo.data


def test_cli_creates_rfq(odoo, client, capsys):
    assert recommend_order.main(["--product", "QD-DEMO", "--budget", "4000"], client=client) == 0
    assert "Created draft RFQ" in capsys.readouterr().out
    po = odoo.data["purchase.order"][0]
    assert po["state"] == "draft" and po["origin"] == "qdopt recommendation"
    assert odoo.data["purchase.order.line"][0]["product_qty"] == 251


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--product", "QD-NOPRICE"], "no vendor price lines"),
        (["--product", "QD-DEMO", "--budget", "5"], "does not cover one unit"),
        (["--product", "NOPE"], "not found"),
    ],
)
def test_cli_errors_exit_2(client, capsys, argv, message):
    assert recommend_order.main(argv, client=client) == 2
    assert message in capsys.readouterr().err


def test_cli_wrong_password(odoo, capsys):
    bad = OdooClient(OdooConfig("http://fake", "qdopt", "admin", "wrong"), proxy_factory=odoo.proxy)
    assert recommend_order.main(["--product", "QD-DEMO"], client=bad) == 2
    assert "Login failed" in capsys.readouterr().err
