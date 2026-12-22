"""Live test against a running Odoo (scripts/odoo_setup.py + scripts/odoo_seed.py).

Runs only when ODOO_URL is set, e.g.
    $env:ODOO_URL = "http://127.0.0.1:8069"; python -m pytest -m odoo
The other settings come from the environment or config/odoo.local.json.
"""

import os

import pytest

pytestmark = [
    pytest.mark.odoo,
    pytest.mark.skipif(not os.environ.get("ODOO_URL"), reason="ODOO_URL not set: no live Odoo"),
]


@pytest.fixture(scope="module")
def client():
    from qdopt.odoo_client import OdooClient, OdooConfig

    c = OdooClient(OdooConfig.load())
    c.connect()
    return c


@pytest.mark.parametrize(
    "kwargs, qty",
    [({}, 500), ({"shelf_life_days": 90}, 251), ({"budget": 4000}, 251), ({"discount_type": "incremental"}, 682)],
)
def test_worked_example_rfq(client, kwargs, qty):
    from qdopt.odoo_client import recommend

    rec = recommend(client, "QD-DEMO", **kwargs)
    assert rec.decision.quantity == qty
    po = client.create_rfq(rec.price.vendor_id, rec.product, qty, rec.rfq_unit_price, rec.note())
    try:
        info = client.read_rfq(po)
        assert info["state"] == "draft"
        assert info["lines"][0]["product_qty"] == qty
        assert info["lines"][0]["price_unit"] == pytest.approx(rec.rfq_unit_price)
    finally:  # keep the demo database tidy
        from qdopt.odoo_client import OdooError

        try:
            client.call("purchase.order", "button_cancel", [po])
        except OdooError:  # button_cancel returns None, which XML-RPC cannot send back
            pass
        client.call("purchase.order", "unlink", [po])


def test_errors_are_clear(client):
    from qdopt.odoo_client import OdooClient, OdooConfig, OdooError, recommend

    with pytest.raises(OdooError, match="no vendor price lines"):
        recommend(client, "QD-NOPRICE")
    with pytest.raises(OdooError, match="does not cover one unit"):
        recommend(client, "QD-DEMO", budget=5)
    cfg = client.config
    bad = OdooClient(OdooConfig(cfg.url, cfg.db, cfg.user, "wrong-password"))
    with pytest.raises(OdooError, match="Login failed"):
        bad.connect()
