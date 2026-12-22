"""Supplier price schedules with quantity discounts.

Two discount structures are supported:

* **all-units**   - the price of the tier reached applies to *every* unit
  of the order (an order of 500 units at the 500+ tier is billed
  500 x 9.00).
* **incremental** - each tier price applies only to the units that fall
  inside that tier (units 1-99 at 10.00, units 100-499 at 9.50, ...).

Quantities are whole units. A tier is described by its ``min_qty``: the
tier covers ``min_qty`` up to (but not including) the next tier's
``min_qty``. This mirrors how Odoo stores supplier price lines
(``product.supplierinfo`` with ``min_qty`` and ``price``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence


class DiscountType(str, Enum):
    ALL_UNITS = "all_units"
    INCREMENTAL = "incremental"


@dataclass(frozen=True)
class PriceBreak:
    """One tier of a price schedule."""

    min_qty: int
    unit_price: float


@dataclass(frozen=True)
class Tier:
    """A tier resolved to an integer quantity interval [lower, upper]."""

    index: int
    lower: int
    upper: int | None  # None = unbounded (last tier)
    unit_price: float


class PriceSchedule:
    """An ordered set of price breaks with a discount type.

    Validation rules:
      * at least one break, the first one starting at ``min_qty == 1``;
      * ``min_qty`` strictly increasing;
      * prices positive and non-increasing (a discount schedule).
    """

    def __init__(
        self,
        breaks: Iterable[PriceBreak | tuple[int, float]],
        discount_type: DiscountType | str = DiscountType.ALL_UNITS,
    ) -> None:
        parsed = [b if isinstance(b, PriceBreak) else PriceBreak(int(b[0]), float(b[1])) for b in breaks]
        if not parsed:
            raise ValueError("a price schedule needs at least one price break")
        parsed.sort(key=lambda b: b.min_qty)
        if parsed[0].min_qty != 1:
            raise ValueError("the first price break must start at min_qty = 1")
        for prev, cur in zip(parsed, parsed[1:]):
            if cur.min_qty == prev.min_qty:
                raise ValueError(f"duplicate min_qty {cur.min_qty}")
            if cur.unit_price > prev.unit_price:
                raise ValueError("unit prices must be non-increasing as quantity grows")
        if any(b.unit_price <= 0 for b in parsed):
            raise ValueError("unit prices must be positive")

        self.breaks: tuple[PriceBreak, ...] = tuple(parsed)
        self.discount_type = DiscountType(discount_type)

        # Cumulative purchase cost of the first (min_qty - 1) units, used by
        # the incremental structure: R[i] = cost of units 1 .. min_qty_i - 1.
        cum = [0.0]
        for prev, cur in zip(self.breaks, self.breaks[1:]):
            cum.append(cum[-1] + prev.unit_price * (cur.min_qty - prev.min_qty))
        self._cum_before: tuple[float, ...] = tuple(cum)

    # ------------------------------------------------------------------ tiers
    @property
    def tiers(self) -> list[Tier]:
        out = []
        for i, b in enumerate(self.breaks):
            upper = self.breaks[i + 1].min_qty - 1 if i + 1 < len(self.breaks) else None
            out.append(Tier(i, b.min_qty, upper, b.unit_price))
        return out

    def tier_index(self, q: int) -> int:
        if q < 1:
            raise ValueError("order quantity must be >= 1")
        idx = 0
        for i, b in enumerate(self.breaks):
            if q >= b.min_qty:
                idx = i
        return idx

    @property
    def base_price(self) -> float:
        """Undiscounted price (first tier)."""
        return self.breaks[0].unit_price

    # ------------------------------------------------------------------ costs
    def tier_price(self, q: int) -> float:
        """Price of the tier that quantity ``q`` falls into."""
        return self.breaks[self.tier_index(q)].unit_price

    def fixed_component(self, tier_index: int) -> float:
        """K_i in P(Q) = p_i * Q + K_i for Q inside tier i.

        Zero for all-units. For incremental schedules it is the extra cost
        paid on earlier, more expensive units, and it is >= 0 whenever prices
        are non-increasing.
        """
        if self.discount_type is DiscountType.ALL_UNITS:
            return 0.0
        b = self.breaks[tier_index]
        return self._cum_before[tier_index] - b.unit_price * (b.min_qty - 1)

    def purchase_cost(self, q: int) -> float:
        """Total amount paid to the supplier for one order of ``q`` units."""
        i = self.tier_index(q)
        return self.breaks[i].unit_price * q + self.fixed_component(i)

    def average_unit_cost(self, q: int) -> float:
        """c(Q): purchase cost per unit for an order of ``q`` units."""
        return self.purchase_cost(q) / q

    # ------------------------------------------------------------------ misc
    @classmethod
    def from_pairs(
        cls, pairs: Sequence[tuple[int, float]], discount_type: DiscountType | str = DiscountType.ALL_UNITS
    ) -> "PriceSchedule":
        return cls(pairs, discount_type)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        body = ", ".join(f"{b.min_qty}+: {b.unit_price:g}" for b in self.breaks)
        return f"PriceSchedule({self.discount_type.value}; {body})"
