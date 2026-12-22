"""Synthetic daily demand (placeholder for the Online Retail II calibrated generator).

Two demand classes, mirroring the Syntetos split planned for the real data:

* **smooth**       - a demand on (almost) every day, with weekly and yearly
                     seasonality and over-dispersed noise (gamma-Poisson);
* **intermittent** - many zero days; on a demand day the size is drawn
                     from the same over-dispersed process.

The generator in O4 will replace these hand-set parameters with ones
estimated from Online Retail II; the simulation code does not change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemandProfile:
    mean_daily: float  # average units per day (over all days)
    cv: float = 0.5  # coefficient of variation of the daily rate (noise)
    weekly_amplitude: float = 0.2  # relative swing of the weekly pattern
    yearly_amplitude: float = 0.2  # relative swing of the yearly pattern
    zero_day_prob: float = 0.0  # > 0 makes demand intermittent
    weekly_phase: float = 0.0
    yearly_phase: float = 0.0

    @property
    def is_intermittent(self) -> bool:
        return self.zero_day_prob >= 0.3


def generate_demand(profile: DemandProfile, days: int, rng: np.random.Generator, start_day: int = 0) -> np.ndarray:
    """Integer demand for ``days`` consecutive days."""
    t = np.arange(start_day, start_day + days)
    season = (1 + profile.weekly_amplitude * np.sin(2 * np.pi * t / 7 + profile.weekly_phase)) * (
        1 + profile.yearly_amplitude * np.sin(2 * np.pi * t / 365 + profile.yearly_phase)
    )
    season = np.clip(season, 0.05, None)

    p_occ = 1.0 - profile.zero_day_prob
    mean_on_demand_day = profile.mean_daily / p_occ * season

    # Gamma-Poisson: rate ~ Gamma(k, mean/k) with k = 1/cv^2, then Poisson.
    if profile.cv > 0:
        k = 1.0 / profile.cv**2
        rate = rng.gamma(shape=k, scale=mean_on_demand_day / k)
    else:
        rate = mean_on_demand_day
    demand = rng.poisson(rate)
    if profile.zero_day_prob > 0:
        demand = demand * (rng.random(days) < p_occ)
    return demand.astype(np.int64)
