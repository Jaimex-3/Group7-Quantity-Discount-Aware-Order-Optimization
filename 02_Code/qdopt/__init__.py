"""qdopt - Quantity-Discount-Aware Order Optimization (Group 7)."""

from .optimizer import (
    Candidate,
    Constraints,
    CostParameters,
    InfeasibleOrderError,
    OrderDecision,
    brute_force,
    eoq,
    is_feasible,
    optimize,
    total_cost,
)
from .schedule import DiscountType, PriceBreak, PriceSchedule, Tier

__all__ = [
    "Candidate",
    "Constraints",
    "CostParameters",
    "DiscountType",
    "InfeasibleOrderError",
    "OrderDecision",
    "PriceBreak",
    "PriceSchedule",
    "Tier",
    "brute_force",
    "eoq",
    "is_feasible",
    "optimize",
    "total_cost",
]

__version__ = "0.1.0"
