"""A small in-memory stand-in for Odoo's XML-RPC API (no Odoo needed).

It understands the calls qdopt makes: version, authenticate, search,
search_read, read, create, write, fields_get and action_confirm, with
domains made of [field, op, value] terms, "|" and dotted paths.
"""

from __future__ import annotations

import copy
import xmlrpc.client
from datetime import date, timedelta

# one2many fields: model -> field -> (comodel, inverse many2one)
O2M = {
    "sale.order": {"order_line": ("sale.order.line", "order_id")},
    "purchase.order": {"order_line": ("purchase.order.line", "order_id")},
}
# many2one fields: model -> field -> comodel
M2O = {
    "stock.quant": {"location_id": "stock.location", "product_id": "product.product"},
    "sale.order.line": {"order_id": "sale.order", "product_id": "product.product"},
    "purchase.order.line": {"order_id": "purchase.order", "product_id": "product.product"},
    "product.supplierinfo": {"partner_id": "res.partner", "product_tmpl_id": "product.template",
                             "product_id": "product.product"},
    "product.product": {"product_tmpl_id": "product.template", "uom_id": "uom.uom"},
    "purchase.order": {"partner_id": "res.partner"},
    "sale.order": {"partner_id": "res.partner"},
}


def _id(v):
    return v[0] if isinstance(v, (list, tuple)) and v else (v or False)


class FakeOdoo:
    def __init__(self, password: str = "secret", db: str = "qdopt", unreachable: bool = False):
        self.password, self.db, self.unreachable = password, db, unreachable
        self.data: dict[str, list[dict]] = {}
        self.calls: list[tuple[str, str]] = []

    # -- data helpers ---------------------------------------------------------
    def add(self, model: str, **vals) -> int:
        rows = self.data.setdefault(model, [])
        rid = max((r["id"] for r in rows), default=0) + 1
        rec = {"id": rid}
        for k, v in vals.items():
            comodel = M2O.get(model, {}).get(k)
            if comodel and isinstance(v, int) and not isinstance(v, bool):
                rec[k] = [v, self._name(comodel, v)]
            else:
                rec[k] = v
        rows.append(rec)
        return rid

    def _name(self, model, rid):
        for r in self.data.get(model, []):
            if r["id"] == rid:
                return r.get("name", f"{model},{rid}")
        return f"{model},{rid}"

    def _values(self, model, rec, path):
        head, _, rest = path.partition(".")
        if head in O2M.get(model, {}):
            comodel, inverse = O2M[model][head]
            subs = [r for r in self.data.get(comodel, []) if _id(r.get(inverse)) == rec["id"]]
            if not rest:
                return [s["id"] for s in subs]
            return [v for s in subs for v in self._values(comodel, s, rest)]
        v = rec.get(head, False)
        if rest:
            comodel = M2O[model][head]
            target = [r for r in self.data.get(comodel, []) if r["id"] == _id(v)]
            return [x for t in target for x in self._values(comodel, t, rest)]
        return [_id(v)]

    def _match(self, model, rec, term):
        field, op, value = term
        vals = self._values(model, rec, field)
        if op == "=":
            return any(v == value for v in vals) if vals else value is False
        if op == "in":
            return any(v in value for v in vals)
        raise NotImplementedError(op)

    def _filter(self, model, domain):
        def ev(tokens, rec):
            t = tokens.pop(0)
            if t == "|":
                a, b = ev(tokens, rec), ev(tokens, rec)
                return a or b
            if t == "&":
                a, b = ev(tokens, rec), ev(tokens, rec)
                return a and b
            return self._match(model, rec, t)

        out = []
        for rec in self.data.get(model, []):
            tokens = list(domain)
            ok = True
            while tokens:
                ok = ev(tokens, rec) and ok
            if ok:
                out.append(rec)
        return out

    # -- proxies --------------------------------------------------------------
    def proxy(self, url):
        if self.unreachable:
            raise ConnectionRefusedError(10061, "connection refused")
        return _Common(self) if url.endswith("/common") else _Object(self)


class _Common:
    def __init__(self, odoo):
        self.o = odoo

    def version(self):
        if self.o.unreachable:
            raise ConnectionRefusedError(10061, "connection refused")
        return {"server_version": "17.0-fake"}

    def authenticate(self, db, user, password, ctx):
        if db != self.o.db:
            raise xmlrpc.client.Fault(1, f'database "{db}" does not exist')
        return 2 if password == self.o.password else False


class _Object:
    def __init__(self, odoo):
        self.o = odoo

    def execute_kw(self, db, uid, password, model, method, args, kwargs):
        o = self.o
        o.calls.append((model, method))
        if password != o.password:
            raise xmlrpc.client.Fault(3, "Access Denied")
        if method == "search_read":
            rows = o._filter(model, args[0])[: kwargs.get("limit") or None]
            fields = kwargs.get("fields")
            return [copy.deepcopy({k: v for k, v in r.items() if not fields or k in fields or k == "id"}) for r in rows]
        if method == "search":
            return [r["id"] for r in o._filter(model, args[0])][: kwargs.get("limit") or None]
        if method == "read":
            ids, fields = args[0], kwargs.get("fields")
            rows = [r for r in o.data.get(model, []) if r["id"] in ids]
            out = []
            for r in rows:
                r = dict(r)
                for f, (comodel, inv) in O2M.get(model, {}).items():
                    r[f] = [s["id"] for s in o.data.get(comodel, []) if _id(s.get(inv)) == r["id"]]
                out.append({k: v for k, v in r.items() if not fields or k in fields or k == "id"})
            return out
        if method == "create":
            vals = dict(args[0])
            lines = vals.pop("order_line", [])
            if model == "purchase.order":
                vals.setdefault("state", "draft")
                vals.setdefault("name", f"P{len(o.data.get(model, [])) + 1:05d}")
            rid = o.add(model, **vals)
            total = 0.0
            for _, _, lv in lines:
                o.add(model + ".line", order_id=rid, **lv)
                total += lv.get("product_qty", 0) * lv.get("price_unit", 0)
            if model == "purchase.order":
                rec = next(r for r in o.data[model] if r["id"] == rid)
                rec["amount_untaxed"] = total
                rec["amount_total"] = total
            return rid
        if method == "write":
            for r in o.data.get(model, []):
                if r["id"] in args[0]:
                    r.update(args[1])
            return True
        if method == "fields_get":
            return {"name": {"type": "char", "string": "Name"}}
        raise xmlrpc.client.Fault(2, f"fake: {model}.{method} not supported")


def seeded(password: str = "secret") -> FakeOdoo:
    """The worked-example product with 12 monthly sales of 100 units, a vendor,
    a product without price lines and one with an expired line."""
    o = FakeOdoo(password)
    vendor = o.add("res.partner", name="Group 7 Demo Supplier")
    other = o.add("res.partner", name="Other Supplier")
    o.add("uom.uom", name="Units")
    internal = o.add("stock.location", name="WH/Stock", usage="internal")
    customer_loc = o.add("stock.location", name="Customers", usage="customer")

    def product(code, name):
        t = o.add("product.template", name=name, default_code=code)
        return o.add("product.product", name=name, default_code=code, product_tmpl_id=t, uom_id=1), t

    demo, demo_t = product("QD-DEMO", "Worked example product")
    for q, p in [(1, 10.0), (100, 9.5), (500, 9.0)]:
        o.add("product.supplierinfo", partner_id=vendor, product_tmpl_id=demo_t, product_id=False, min_qty=q,
              price=p, delay=7, date_start=False, date_end=False, sequence=1)
    o.add("product.supplierinfo", partner_id=other, product_tmpl_id=demo_t, product_id=False, min_qty=1,
          price=9.9, delay=3, date_start=False, date_end=False, sequence=5)
    o.add("product.supplierinfo", partner_id=vendor, product_tmpl_id=demo_t, product_id=False, min_qty=1000,
          price=1.0, delay=7, date_start="2001-01-01", date_end="2001-12-31", sequence=1)  # expired
    end = date(2011, 5, 31)
    for k in range(12):
        so = o.add("sale.order", name=f"S{k}", state="sale", date_order=f"{(end - timedelta(days=30 * k))} 12:00:00")
        o.add("sale.order.line", order_id=so, product_id=demo, product_uom_qty=100.0)
    old = o.add("sale.order", name="S-old", state="sale", date_order="2009-01-01 12:00:00")
    o.add("sale.order.line", order_id=old, product_id=demo, product_uom_qty=5000.0)  # outside the window
    draft = o.add("sale.order", name="S-draft", state="draft", date_order="2011-05-01 12:00:00")
    o.add("sale.order.line", order_id=draft, product_id=demo, product_uom_qty=999.0)  # not confirmed
    o.add("stock.quant", product_id=demo, quantity=40.0, location_id=internal)
    o.add("stock.quant", product_id=demo, quantity=7.0, location_id=customer_loc)

    product("QD-NOPRICE", "Product without price lines")
    late, late_t = product("QD-LATE", "Price lines from 10 units")
    o.add("product.supplierinfo", partner_id=vendor, product_tmpl_id=late_t, product_id=False, min_qty=10,
          price=4.0, delay=2, date_start=False, date_end=False, sequence=1)
    nosale, nosale_t = product("QD-NOSALE", "Never sold")
    o.add("product.supplierinfo", partner_id=vendor, product_tmpl_id=nosale_t, product_id=False, min_qty=1,
          price=4.0, delay=2, date_start=False, date_end=False, sequence=1)
    return o
