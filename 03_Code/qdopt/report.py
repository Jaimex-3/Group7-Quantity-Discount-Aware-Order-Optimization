"""Figures for the results (static PNGs for the documents)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .experiment import _ci  # noqa: E402
from .simulation import POLICIES, POLICY_NAMES  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = {"all_units": "#257de0", "incremental": "#f47230"}  # categorical slots 1, 2
TYPE_LABEL = {"all_units": "All-units", "incremental": "Incremental"}
DIVERGING = ["#a8282a", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _title(fig, title, subtitle):
    fig.text(0.0, 1.06, title, fontsize=12.5, fontweight="bold", color=INK, ha="left", transform=fig.transFigure)
    fig.text(0.0, 1.01, subtitle, fontsize=9.5, color=INK_2, ha="left", transform=fig.transFigure)


def fig_cost_index(df: pd.DataFrame, path: Path, demand_label: str = "synthetic demand") -> None:
    """Mean cost index (A = 100) per policy with 95 % CI, by discount type."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(POLICIES))[::-1]
    offsets = {"all_units": 0.13, "incremental": -0.13}
    for kind, off in offsets.items():
        for yi, p in zip(y, POLICIES):
            g = df[(df.policy == p) & (df.discount_type == kind)].cost_index
            m, lo, hi = _ci(g.values)
            ax.plot([lo, hi], [yi + off] * 2, color=SERIES[kind], lw=2, solid_capstyle="round")
            ax.plot(m, yi + off, "o", ms=8, color=SERIES[kind], mec="white", mew=2,
                    label=TYPE_LABEL[kind] if p == "A" else None)
            if p != "A":
                ax.text(hi + 0.25, yi + off, f"{m:.1f}", va="center", fontsize=10.5, color=INK)
    ax.axvline(100, color=AXIS, lw=1, zorder=0)
    ax.set_yticks(y, [POLICY_NAMES[p] for p in POLICIES], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Annual total cost index (policy A = 100, lower is better)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    _title(fig, "Total cost by ordering policy", f"Mean over scenarios with 95% confidence interval; {demand_label}")
    fig.savefig(path)
    plt.close(fig)


def fig_saving_distribution(df: pd.DataFrame, path: Path) -> None:
    """Per-scenario saving of D vs A and D vs B (small multiples, shared x)."""
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    pairs = [("A", "vs A  static min/max"), ("B", "vs B  classic EOQ")]
    savings = {p: 100 * (wide[p] - wide["D"]) / wide[p] for p, _ in pairs}
    lo = min(s.min() for s in savings.values())
    hi = min(max(s.quantile(0.99) for s in savings.values()), 40)
    bins = np.arange(np.floor(lo), hi + 1, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for ax, (p, label) in zip(axes, pairs):
        s = savings[p].clip(upper=hi)
        ax.hist(s, bins=bins, color=SERIES["all_units"], edgecolor="white", linewidth=1)
        ax.axvline(0, color=INK_2, lw=1)
        share = 100 * (savings[p] > 1e-6).mean()
        ax.set_title(f"D {label}", fontsize=10, color=INK, loc="left")
        ax.text(0.98, 0.92, f"D cheaper in {share:.0f}%\nmean saving {savings[p].mean():.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Saving of policy D (% of total cost)")
    axes[0].set_ylabel("Scenarios")
    _title(fig, "Where policy D saves money", "One bar per 1% of saving; values above the 99th percentile shown in the last bar")
    fig.savefig(path)
    plt.close(fig)


def fig_rq3_heatmap(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Mean D-vs-B saving by discount depth and by where the deepest break sits."""
    wide = df.pivot(index="scenario_id", columns="policy", values="total_cost")
    info = df[df.policy == "D"].set_index("scenario_id")
    s = 100 * (wide["B"] - wide["D"]) / wide["B"]
    ratio_bins = [0, 1, 2, 3, 6]
    ratio_lbl = ["< 1x", "1-2x", "2-3x", "> 3x"]
    disc_bins = [0, 0.07, 0.13, 0.21]
    disc_lbl = ["2-7%", "7-13%", "13-20%"]
    t = pd.DataFrame(
        {
            "saving": s,
            "ratio": pd.cut(info.break_ratio, ratio_bins, labels=ratio_lbl),
            "disc": pd.cut(info.max_discount, disc_bins, labels=disc_lbl),
        }
    )
    mean = t.pivot_table(index="disc", columns="ratio", values="saving", aggfunc="mean", observed=False)
    n = t.pivot_table(index="disc", columns="ratio", values="saving", aggfunc="count", observed=False)
    # reindex: a cell without scenarios stays empty (NaN) instead of failing
    mean = mean.reindex(index=disc_lbl[::-1], columns=ratio_lbl)
    n = n.reindex(index=disc_lbl[::-1], columns=ratio_lbl)

    # Diverging: red = D dearer than B, gray = no difference, blue = D cheaper.
    vmax = max(1.0, float(np.nanmax(np.abs(mean.values))))
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.imshow(mean.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            v, k = mean.values[i, j], n.values[i, j]
            if np.isnan(v):
                continue
            dark = abs(v) / vmax > 0.55
            ax.text(j, i, f"{v:.1f}%\nn={int(k)}", ha="center", va="center", fontsize=8.5,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(ratio_lbl)), ratio_lbl)
    ax.set_yticks(range(len(disc_lbl)), disc_lbl[::-1])
    ax.set_xlabel("Deepest price break, as a multiple of the classic EOQ")
    ax.set_ylabel("Deepest discount")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    _title(fig, "RQ3: when is the discount worth taking?", "Mean saving of policy D over classic EOQ (B); blue = D cheaper, red = D dearer")
    fig.savefig(path)
    plt.close(fig)
    return mean.round(2)


def fig_generator_example(calibration: pd.DataFrame, gens: dict, codes: list, path: Path, seed: int = 2026,
                          n_paths: int = 50) -> None:
    """Weekly demand of real products vs generated paths (calibration period)."""
    fig, axes = plt.subplots(len(codes), 1, figsize=(7.6, 2.4 * len(codes)), sharex=True)
    axes = np.atleast_1d(axes)
    weeks = calibration.index.to_period("W")
    for ax, code in zip(axes, codes):
        g = gens[code]
        rng = np.random.default_rng(seed)
        real = pd.Series(g.series, index=calibration.index).groupby(weeks).sum()
        paths = np.array([pd.Series(g.generate(g.length, rng, start=0), index=calibration.index).groupby(weeks).sum()
                          for _ in range(n_paths)])
        x = real.index.to_timestamp()
        lo, hi = np.percentile(paths, [10, 90], axis=0)
        ax.fill_between(x, lo, hi, color=SERIES["all_units"], alpha=0.18, lw=0, label="Generated, 10-90% band")
        ax.plot(x, paths[0], color=SERIES["all_units"], lw=1.2, label="One generated path")
        ax.plot(x, real.values, color=INK, lw=1.4, label="Real")
        ax.set_title(f"{code}  ({g.demand_class}, {g.method} model)", fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("Units / week")
    import matplotlib.dates as mdates

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper left", ncol=3, bbox_to_anchor=(0.0, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _title(fig, "Calibrated generator: real vs generated demand",
           f"Weekly totals, Dec 2009 - May 2011; {n_paths} generated paths per product")
    fig.savefig(path)
    plt.close(fig)


def fig_sensitivity(table: pd.DataFrame, path: Path) -> None:
    """Saving of D over B and over A for each factor level (one panel per factor)."""
    from .sensitivity import FACTOR_LABELS

    factors = list(dict.fromkeys(table.factor))
    ncol = 4
    nrow = int(np.ceil(len(factors) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.5, 2.7 * nrow), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    series = [("D vs B", SERIES["all_units"], "D vs classic EOQ (B)"), ("D vs A", SERIES["incremental"], "D vs static min/max (A)")]
    for ax, f in zip(axes, factors):
        t = table[table.factor == f].sort_values("level")
        x = np.arange(len(t))
        for key, color, label in series:
            ax.fill_between(x, t[f"{key} CI low"], t[f"{key} CI high"], color=color, alpha=0.18, lw=0)
            ax.plot(x, t[f"{key} saving (%)"], "o-", color=color, ms=4, lw=1.6, label=label)
        ax.axhline(0, color=INK_2, lw=0.9)
        lv = [f"{v:g}" if f not in ("h", "max_discount") else f"{100 * v:g}%" for v in t.level]
        ax.set_xticks(x, lv, fontsize=8.5)
        ax.set_title(FACTOR_LABELS[f], fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes[len(factors):]:
        ax.axis("off")
    for ax in axes[::ncol]:
        ax.set_ylabel("Saving of D (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, frameon=False, loc="center", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _title(fig, "Sensitivity analysis: one factor at a time",
           "Mean saving of policy D with 95% CI; calibrated scenarios, other factors at their scenario values")
    fig.savefig(path)
    plt.close(fig)
