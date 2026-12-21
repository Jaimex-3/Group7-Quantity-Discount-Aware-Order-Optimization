"""Odoo integration through the external XML-RPC API (objective O3).

The service reads a product's vendor price lines (``product.supplierinfo``)
and its confirmed sales, computes the recommended order quantity with
``optimize()`` and writes a **draft** request for quotation
(``purchase.order`` in state ``draft``). It never confirms the order: a buyer
reviews the RFQ in Odoo and clicks *Confirm Order*.

Settings come from environment variables, or from a JSON file that is kept
out of version control (``config/odoo.local.json``, see
``config/odoo.example.json``):

    ODOO_URL       e.g. http://localhost:8069
    ODOO_DB        database name
    ODOO_USER      login
    ODOO_API_KEY   API key (or ODOO_PASSWORD)

Odoo's price lines describe an all-units schedule (the price of the line
whose minimum quantity is reached applies to the whole order line).
Incremental schedules are not stored in Odoo; they are read from
``config/incremental_tiers.json`` (final document, Section 4.3).
"""

from __future__ import annotations

import html
import json
import math
import os
import socket
import xmlrpc.client
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from .optimizer import Constraints, CostParameters, InfeasibleOrderError, OrderDecision, optimize
from .schedule import PriceSchedule

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
LOCAL_CONFIG = CONFIG_DIR / "odoo.local.json"
INCREMENTAL_TIERS = CONFIG_DIR / "incremental_tiers.json"
RFQ_ORIGIN = "qdopt recommendation"


class OdooError(RuntimeError):
    """A problem the user can act on; the message says what to do."""


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class OdooConfig:
    url: str
    db: str
    user: str
    secret: str = field(repr=False)  # API key or password

    @classmethod
    def load(cls, path: Path | None = LOCAL_CONFIG, env: dict | None = None) -> "OdooConfig":
        """Environment variables first, then the local JSON file."""
        env = os.environ if env is None else env
        file_cfg: dict = {}
        if path is not None and Path(path).exists():
            file_cfg = json.loads(Path(path).read_text(encoding="utf-8"))

        def get(key: str, *alts: str) -> str | None:
            for k in (key, *alts):
                if env.get(k):
                    return env[k]
            for k in (key, *alts):
                v = file_cfg.get(k.removeprefix("ODOO_").lower())
                if v:
                    return str(v)
            return None

        values = {
            "url": get("ODOO_URL"),
            "db": get("ODOO_DB"),
            "user": get("ODOO_USER"),
            "secret": get("ODOO_API_KEY", "ODOO_PASSWORD"),
        }
        missing = [k for k, v in values.items() if not v]
        if missing:
            names = {"url": "ODOO_URL", "db": "ODOO_DB", "user": "ODOO_USER", "secret": "ODOO_API_KEY"}
            raise OdooError(
                "Odoo settings missing: " + ", ".join(names[m] for m in missing)
                + f". Set them as environment variables or in {LOCAL_CONFIG.name} (see odoo.example.json)."
            )
        return cls(values["url"].rstrip("/"), values["db"], values["user"], values["secret"])


# --------------------------------------------------------------------------- client


@dataclass(frozen=True)
class Product:
    id: int
    template_id: int
    code: str | None
    name: str
    uom_id: int | None = None


@dataclass(frozen=True)
class PriceInfo:
    schedule: PriceSchedule
    vendor_id: int
    vendor_name: str
    lead_time_days: int
    source: str  # "odoo price lines" or the incremental tiers file


@dataclass(frozen=True)
class DemandInfo:
    annual_demand: float
    units: float
    date_from: date
    date_to: date
    orders: int


class OdooClient:
    def __init__(self, config: OdooConfig, proxy_factory=None, timeout: float = 30) -> None:
        self.config = config
        self._factory = proxy_factory or (lambda url: xmlrpc.client.ServerProxy(url, allow_none=True))
        self._timeout = timeout
        self.uid: int | None = None
        self._models = None

    # -- connection --------------------------------------------------------

    def connect(self) -> int:
        url = self.config.url
        old = socket.getdefaulttimeout()
        socket.setdefaulttimeout(self._timeout)
        try:
            common = self._factory(f"{url}/xmlrpc/2/common")
            version = common.version()
            uid = common.authenticate(self.config.db, self.config.user, self.config.secret, {})
        except (ConnectionError, OSError) as e:
            raise OdooError(f"Cannot reach Odoo at {url} ({e}). Is the container running? (docker compose up -d)") from e
        except xmlrpc.client.Fault as e:
            msg = _fault_text(e)
            if "database" in msg.lower() and "not exist" in msg.lower():
                raise OdooError(f"Database '{self.config.db}' does not exist on {url}.") from e
            raise OdooError(f"Odoo refused the login: {msg}") from e
        finally:
            socket.setdefaulttimeout(old)
        if not uid:
            raise OdooError(
                f"Login failed for user '{self.config.user}' on database '{self.config.db}': "
                "check ODOO_USER and ODOO_API_KEY (or ODOO_PASSWORD)."
            )
        self.uid = int(uid)
        self.server_version = version.get("server_version") if isinstance(version, dict) else None
        self._models = self._factory(f"{url}/xmlrpc/2/object")
        return self.uid

    def call(self, model: str, method: str, *args, **kwargs):
        if self._models is None:
            self.connect()
        try:
            return self._models.execute_kw(self.config.db, self.uid, self.config.secret, model, method, list(args), kwargs)
        except xmlrpc.client.Fault as e:
            raise OdooError(f"Odoo error in {model}.{method}: {_fault_text(e)}") from e
        except (ConnectionError, OSError) as e:
            raise OdooError(f"Lost the connection to Odoo at {self.config.url} ({e}).") from e

    def fields(self, model: str) -> dict:
        return self.call(model, "fields_get", attributes=["string", "type", "relation", "required"])

    # -- reading ------------------------------------------------------------

    def find_product(self, ref: str) -> Product:
        """By internal reference (default_code), then by exact name."""
        cols = ["id", "product_tmpl_id", "default_code", "name", "uom_id"]
        rows = self.call("product.product", "search_read", [["default_code", "=", ref]], fields=cols, limit=2)
        if not rows:
            rows = self.call("product.product", "search_read", [["name", "=", ref]], fields=cols, limit=2)
        if not rows:
            raise OdooError(f"Product '{ref}' not found in Odoo (searched internal reference and name).")
        if len(rows) > 1:
            raise OdooError(f"More than one product matches '{ref}'; use the internal reference.")
        r = rows[0]
        return Product(
            id=r["id"],
            template_id=_m2o_id(r["product_tmpl_id"]),
            code=r.get("default_code") or None,
            name=r["name"],
            uom_id=_m2o_id(r.get("uom_id")),
        )

    def price_lines(self, product: Product, on: date | None = None) -> list[dict]:
        """Vendor price lines valid on ``on`` (default today) for the product."""
        on = on or date.today()
        domain = [
            ["product_tmpl_id", "=", product.template_id],
            "|", ["product_id", "=", False], ["product_id", "=", product.id],
        ]
        cols = ["partner_id", "min_qty", "price", "delay", "date_start", "date_end", "sequence"]
        rows = self.call("product.supplierinfo", "search_read", domain, fields=cols)
        valid = []
        for r in rows:
            start, end = _date(r.get("date_start")), _date(r.get("date_end"))
            if (start and start > on) or (end and end < on):
                continue
            valid.append(r)
        return valid

    def price_info(self, product: Product, discount_type: str = "all_units", vendor: str | None = None,
                   tiers_file: Path = INCREMENTAL_TIERS) -> PriceInfo:
        lines = self.price_lines(product)
        if not lines:
            raise OdooError(
                f"Product '{product.code or product.name}' has no vendor price lines in Odoo "
                "(Purchase tab of the product). Add at least one line with minimum quantity 1."
            )
        by_vendor: dict[int, list[dict]] = {}
        names: dict[int, str] = {}
        for r in lines:
            vid = _m2o_id(r["partner_id"])
            by_vendor.setdefault(vid, []).append(r)
            names[vid] = _m2o_name(r["partner_id"])
        if vendor:
            match = [v for v, n in names.items() if n == vendor]
            if not match:
                raise OdooError(f"Vendor '{vendor}' has no price lines for this product; vendors: {sorted(names.values())}.")
            vid = match[0]
        else:  # the vendor with the first line in Odoo's order (sequence), as Odoo itself does
            vid = _m2o_id(sorted(lines, key=lambda r: (r.get("sequence") or 0, r["id"] if "id" in r else 0))[0]["partner_id"])
        vlines = by_vendor[vid]
        lead = int(max((r.get("delay") or 0) for r in vlines))

        if discount_type == "incremental":
            pairs = self._incremental_pairs(product, tiers_file)
            source = tiers_file.name
        elif discount_type == "all_units":
            best: dict[int, float] = {}
            for r in vlines:
                q = max(1, int(math.ceil(r["min_qty"] or 0)))
                best[q] = min(best.get(q, math.inf), float(r["price"]))
            pairs = sorted(best.items())
            source = "odoo price lines"
        else:
            raise OdooError(f"Unknown discount type '{discount_type}' (use all_units or incremental).")
        if pairs[0][0] != 1:
            raise OdooError(
                f"The price lines of '{product.code or product.name}' start at quantity {pairs[0][0]}; "
                "add a line with minimum quantity 1 (or 0) so every order quantity has a price."
            )
        # A higher break with a higher price is never used: keep a non-increasing schedule.
        clean = [pairs[0]]
        for q, p in pairs[1:]:
            if p < clean[-1][1]:
                clean.append((q, p))
        try:
            schedule = PriceSchedule(clean, discount_type)
        except ValueError as e:
            raise OdooError(f"Invalid price tiers for '{product.code or product.name}': {e}") from e
        return PriceInfo(schedule, vid, names[vid], lead, source)

    @staticmethod
    def _incremental_pairs(product: Product, tiers_file: Path) -> list[tuple[int, float]]:
        if not Path(tiers_file).exists():
            raise OdooError(f"Incremental tiers are not stored in Odoo; {tiers_file} is missing.")
        data = json.loads(Path(tiers_file).read_text(encoding="utf-8"))
        entry = data.get(product.code or "") or data.get(product.name)
        if not entry:
            raise OdooError(f"No incremental tiers for '{product.code or product.name}' in {Path(tiers_file).name}.")
        return sorted((int(q), float(p)) for q, p in entry["tiers"])

    def demand(self, product: Product, days: int = 365, as_of: date | None = None) -> DemandInfo:
        """Annual demand from confirmed sales orders in the ``days`` days up to ``as_of``
        (default: the date of the product's latest confirmed sale)."""
        orders = self.call(
            "sale.order", "search_read",
            [["state", "in", ["sale", "done"]], ["order_line.product_id", "=", product.id]],
            fields=["date_order"],
        )
        if not orders:
            raise OdooError(f"No confirmed sales for '{product.code or product.name}'; annual demand cannot be estimated.")
        dates = {o["id"]: _date(o["date_order"]) for o in orders}
        end = as_of or max(dates.values())
        start = end - timedelta(days=days - 1)
        in_window = [oid for oid, d in dates.items() if start <= d <= end]
        units = 0.0
        if in_window:
            lines = self.call("sale.order.line", "search_read",
                              [["order_id", "in", in_window], ["product_id", "=", product.id]],
                              fields=["product_uom_qty"])
            units = float(sum(l["product_uom_qty"] for l in lines))
        if units <= 0:
            raise OdooError(f"No sales of '{product.code or product.name}' between {start} and {end}.")
        return DemandInfo(units * 365.0 / days, units, start, end, len(in_window))

    def on_hand(self, product: Product) -> float:
        rows = self.call("stock.quant", "search_read",
                         [["product_id", "=", product.id], ["location_id.usage", "=", "internal"]], fields=["quantity"])
        return float(sum(r["quantity"] for r in rows))

    # -- writing ------------------------------------------------------------

    def create_rfq(self, vendor_id: int, product: Product, qty: int, price_unit: float, note: str,
                   description: str | None = None) -> int:
        """Create a draft purchase order (RFQ). It is NOT confirmed."""
        line = {"product_id": product.id, "product_qty": qty, "price_unit": price_unit}
        if description:
            line["name"] = description
        if product.uom_id:
            line["product_uom"] = product.uom_id
        po_id = self.call("purchase.order", "create", {
            "partner_id": vendor_id,
            "origin": RFQ_ORIGIN,
            "notes": "".join(f"<p>{html.escape(line)}</p>" for line in note.splitlines()),  # html field
            "order_line": [[0, 0, line]],
        })
        return int(po_id)

    def read_rfq(self, po_id: int) -> dict:
        po = self.call("purchase.order", "read", [po_id], fields=["name", "state", "partner_id", "amount_untaxed", "amount_total", "order_line"])[0]
        lines = self.call("purchase.order.line", "read", po["order_line"], fields=["product_id", "product_qty", "price_unit"])
        po["lines"] = lines
        return po


# --------------------------------------------------------------------------- recommendation


@dataclass(frozen=True)
class Recommendation:
    product: Product
    price: PriceInfo
    demand: DemandInfo
    params: CostParameters
    constraints: Constraints
    decision: OrderDecision
    on_hand: float | None = None

    @property
    def rfq_unit_price(self) -> float:
        """Average unit cost of the order: the tier price for all-units, P(Q)/Q for incremental."""
        return round(self.decision.order_value / self.decision.quantity, 4)

    def note(self) -> str:
        d, p = self.decision, self.params
        sched = ", ".join(f"{b.min_qty}+: {b.unit_price:g}" for b in self.price.schedule.breaks)
        binding = ", ".join(d.binding_constraints) or "none"
        limits = []
        c = self.constraints
        if c.capacity is not None:
            limits.append(f"capacity {c.capacity:g} units")
        if c.budget is not None:
            limits.append(f"budget {c.budget:,.2f} per order")
        if c.shelf_life_years is not None:
            limits.append(f"shelf life {c.shelf_life_years * 365:g} days (Q <= {int(p.annual_demand * c.shelf_life_years)})")
        lines = [
            "Recommended by qdopt (quantity-discount-aware ordering). Draft only: review and confirm manually.",
            f"Q = {d.quantity} units at {self.rfq_unit_price:.2f} per unit "
            f"({self.price.schedule.discount_type.value.replace('_', '-')} tiers: {sched}; source: {self.price.source}).",
            f"Annual total cost {d.total_cost:,.2f} = purchase {d.purchase_cost:,.2f} + ordering {d.ordering_cost:,.2f} "
            f"+ holding {d.holding_cost:,.2f}; {d.orders_per_year:.2f} orders per year.",
            f"Inputs: annual demand D = {p.annual_demand:,.1f} (confirmed sales {self.demand.date_from} to "
            f"{self.demand.date_to}), ordering cost S = {p.ordering_cost:g}, holding rate h = {100 * p.holding_rate:g}%.",
            f"Constraints: {', '.join(limits) or 'none'}. Binding constraints: {binding}.",
        ]
        if self.on_hand is not None:
            lines.append(f"Stock on hand when recommended: {self.on_hand:g}.")
        return "\n".join(lines)


def recommend(client: OdooClient, product_ref: str, *, ordering_cost: float = 50.0, holding_rate: float = 0.20,
              discount_type: str = "all_units", capacity: int | None = None, budget: float | None = None,
              shelf_life_days: float | None = None, vendor: str | None = None, history_days: int = 365,
              tiers_file: Path = INCREMENTAL_TIERS) -> Recommendation:
    product = client.find_product(product_ref)
    price = client.price_info(product, discount_type, vendor, tiers_file)
    dem = client.demand(product, history_days)
    params = CostParameters(dem.annual_demand, ordering_cost, holding_rate)
    cons = Constraints(capacity=capacity, budget=budget,
                       shelf_life_years=None if shelf_life_days is None else shelf_life_days / 365.0)
    try:
        decision = optimize(price.schedule, params, cons)
    except InfeasibleOrderError as e:
        cheapest = price.schedule.purchase_cost(1)
        detail = []
        if budget is not None and budget < cheapest:
            detail.append(f"the budget of {budget:,.2f} does not cover one unit ({cheapest:,.2f})")
        if cons.quantity_caps(params) and min(cons.quantity_caps(params).values()) < 1:
            detail.append("the capacity or shelf-life limit allows less than one unit")
        raise OdooError(
            f"No order quantity for '{product.code or product.name}' satisfies the constraints"
            + (": " + "; ".join(detail) if detail else "") + ". No RFQ was created."
        ) from e
    try:
        stock = client.on_hand(product)
    except OdooError:
        stock = None
    return Recommendation(product, price, dem, params, cons, decision, stock)


# --------------------------------------------------------------------------- helpers


def _fault_text(e: xmlrpc.client.Fault) -> str:
    text = str(getattr(e, "faultString", e)).strip()
    return text.splitlines()[-1] if text else str(e)


def _m2o_id(v):
    if isinstance(v, (list, tuple)):
        return v[0] if v else None
    return v or None


def _m2o_name(v) -> str:
    return v[1] if isinstance(v, (list, tuple)) and len(v) > 1 else str(v)


def _date(v) -> date | None:
    if not v:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.fromisoformat(str(v)[:19]).date()
