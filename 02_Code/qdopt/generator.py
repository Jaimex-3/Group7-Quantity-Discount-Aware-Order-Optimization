"""Demand scenario generator calibrated on Online Retail II (objective O4).

Each selected product gets its own generator, fitted on the product's daily
calibration series (01.12.2009 - 31.05.2011, 547 days). A generated path of
``n`` days is aligned with a window of the calibration calendar that starts on
a random day ``s`` (``0 <= s <= 547 - n``), so a 365-day path keeps the
level, trend and position in the year of the real series, while the noise is
new. Two models, chosen by the Syntetos class (final document, Section 5.4):

**smooth / erratic - STL + block bootstrap.**
The series is decomposed with statsmodels ``STL`` (period 7, robust). Less
than two years of data are available, so the yearly pattern stays in the
trend component. New residual paths are built from **14-day blocks** of the
real residuals; each block starts on the same weekday as the day it fills, so
the weekly pattern of the residuals (Saturdays have no sales) is kept. The
path is ``trend + seasonal + residual``, rounded and clipped at 0.
Block length: 14 days kept the lag-7 autocorrelation closer to the real
series than 7 days in our fidelity runs, with the same accuracy on the mean.

**intermittent / lumpy - occurrence and size resampled separately.**
Demand occurrence (a 0/1 series) is resampled in **7-day blocks** whose start
lies on the same weekday within +-28 days of the calendar position being
filled (a local block bootstrap); each demand day then gets a size drawn from
the real non-zero sizes within +-28 days of that position. This keeps the
share of zero days, the inter-demand interval, the size distribution and the
yearly level. An unconditional bootstrap of intervals and sizes lost the
weekly and yearly pattern (lag-1 and lag-7 autocorrelation off by up to 0.35).

``fidelity_table`` compares generated and real series (Section 5.4) on the
mean, CV, share of zero days, ADI, CV^2 and lag-1 / lag-7 autocorrelation,
against the tolerances in ``TOLERANCES``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import adi_cv2

STL_PERIOD = 7
STL_BLOCK_DAYS = 14
OCCURRENCE_BLOCK_DAYS = 7
LOCAL_WINDOW_DAYS = 28

# Accepted difference between the mean statistic of generated paths and the
# real calibration series. "rel" = relative difference, "abs" = absolute.
TOLERANCES = {
    "mean": ("rel", 0.10),
    "cv": ("rel", 0.20),
    "zero_share": ("abs", 0.10),
    "adi": ("rel", 0.15),
    "cv2": ("rel", 0.30),
    "acf1": ("abs", 0.15),
    "acf7": ("abs", 0.15),
}


def _acf(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    d = float((x * x).sum())
    return float((x[:-lag] * x[lag:]).sum() / d) if d > 0 and len(x) > lag else 0.0


def series_stats(x: np.ndarray) -> dict:
    """The fidelity statistics of one daily series."""
    x = np.asarray(x, dtype=float)
    adi, cv2 = adi_cv2(x)
    m = x.mean()
    return {
        "mean": float(m),
        "cv": float(x.std() / m) if m > 0 else float("nan"),
        "zero_share": float((x == 0).mean()),
        "adi": adi,
        "cv2": cv2,
        "acf1": _acf(x, 1),
        "acf7": _acf(x, 7),
    }


@dataclass
class DemandGenerator:
    """Generator for one product, fitted on its calibration series."""

    series: np.ndarray
    demand_class: str
    method: str = ""

    def __post_init__(self) -> None:
        self.series = np.asarray(self.series, dtype=float)
        if len(self.series) < 4 * STL_PERIOD or self.series.sum() <= 0:
            raise ValueError("series too short or without demand")
        if not self.method:
            self.method = "stl" if self.demand_class in ("smooth", "erratic") else "occurrence"
        if self.method == "stl":
            from statsmodels.tsa.seasonal import STL

            res = STL(self.series, period=STL_PERIOD, robust=True).fit()
            self.base = np.asarray(res.trend) + np.asarray(res.seasonal)
            self.resid = np.asarray(res.resid)
        elif self.method == "occurrence":
            self.occ = self.series > 0
            self.nz_idx = np.flatnonzero(self.occ)
        else:
            raise ValueError(f"unknown method {self.method!r}")

    @property
    def length(self) -> int:
        return len(self.series)

    def generate(self, n_days: int, rng: np.random.Generator, start: int | None = None) -> np.ndarray:
        """Integer demand for ``n_days`` days (``n_days`` <= calibration length)."""
        N = self.length
        if not 1 <= n_days <= N:
            raise ValueError(f"n_days must be in 1..{N}")
        if start is None:
            start = int(rng.integers(0, N - n_days + 1))
        if self.method == "stl":
            x = self.base[start : start + n_days] + self._stl_residuals(n_days, start, rng)
        else:
            x = self._occurrence_path(n_days, start, rng)
        return np.clip(np.round(x), 0, None).astype(np.int64)

    # -- models -----------------------------------------------------------

    def _stl_residuals(self, n: int, start: int, rng: np.random.Generator) -> np.ndarray:
        b = STL_BLOCK_DAYS
        N = self.length
        out = np.empty(n)
        t = 0
        while t < n:
            wd = (start + t) % 7  # weekday offset of the day being filled
            k = rng.integers(0, (N - b - wd) // 7 + 1)
            s = wd + 7 * int(k)
            m = min(b, n - t)
            out[t : t + m] = self.resid[s : s + m]
            t += m
        return out

    def _occurrence_path(self, n: int, start: int, rng: np.random.Generator) -> np.ndarray:
        b, w = OCCURRENCE_BLOCK_DAYS, LOCAL_WINDOW_DAYS
        N = self.length
        out = np.zeros(n)
        t = 0
        steps = np.arange(-(w // 7), w // 7 + 1) * 7
        while t < n:
            pos = start + t
            cand = pos + steps
            cand = cand[(cand >= 0) & (cand <= N - b)]
            s = int(rng.choice(cand)) if len(cand) else int(min(max(pos, 0), N - b))
            m = min(b, n - t)
            for j in np.flatnonzero(self.occ[s : s + m]):
                p = start + t + j
                lo, hi = np.searchsorted(self.nz_idx, [p - w, p + w + 1])
                pool = self.nz_idx[lo:hi] if hi > lo else self.nz_idx
                out[t + j] = self.series[int(rng.choice(pool))]
            t += m
        return out


def build_generators(calibration: pd.DataFrame, selected: pd.DataFrame) -> dict[str, DemandGenerator]:
    """One generator per selected product (``selected`` from selected_products.csv)."""
    return {
        str(r.StockCode): DemandGenerator(calibration[str(r.StockCode)].to_numpy(), r.demand_class)
        for r in selected.itertuples()
    }


def fidelity_table(gens: dict[str, DemandGenerator], n_paths: int = 50, seed: int = 2026) -> pd.DataFrame:
    """Real vs generated statistics per product.

    Each product gets ``n_paths`` paths of the full calibration length (so the
    window is the whole calibration period); the mean of each statistic over
    the paths is compared with the real series. One row per product and
    metric, with the tolerance and whether it is met.
    """
    rows = []
    for i, (code, g) in enumerate(gens.items()):
        rng = np.random.default_rng([seed, i])
        real = series_stats(g.series)
        gen = pd.DataFrame([series_stats(g.generate(g.length, rng, start=0)) for _ in range(n_paths)]).mean()
        for metric, (kind, tol) in TOLERANCES.items():
            r, v = real[metric], float(gen[metric])
            diff = (v - r) / r if kind == "rel" else v - r
            rows.append(
                {
                    "StockCode": code,
                    "demand_class": g.demand_class,
                    "method": g.method,
                    "metric": metric,
                    "real": r,
                    "generated": v,
                    "difference": diff,
                    "difference_type": "relative" if kind == "rel" else "absolute",
                    "tolerance": tol,
                    "within_tolerance": bool(abs(diff) <= tol),
                }
            )
    return pd.DataFrame(rows)
