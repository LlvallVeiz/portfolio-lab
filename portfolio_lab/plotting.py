"""Matplotlib plots (headless Agg backend, saved to PNG).

Plots are generated only when the CLI ``plot`` command (or a caller)
explicitly asks for them; nothing here runs at import time beyond
selecting the non-interactive backend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import drawdown_series  # noqa: E402


def _save(fig: plt.Figure, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_frontier(
    sampled: dict[str, np.ndarray],
    frontier_idx: np.ndarray,
    named_points: dict[str, dict[str, float]],
    path: str | Path,
) -> Path:
    """Scatter of sampled portfolios coloured by Sharpe, frontier line,
    and named markers (e.g. equal weight, GMV, max-Sharpe sample)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        sampled["volatilities"],
        sampled["returns"],
        c=sampled["sharpe"],
        cmap="viridis",
        s=8,
        alpha=0.6,
        label="Random long-only portfolios",
    )
    fig.colorbar(scatter, ax=ax, label="Sharpe ratio")
    if len(frontier_idx):
        order = np.argsort(sampled["volatilities"][frontier_idx])
        idx = frontier_idx[order]
        ax.plot(
            sampled["volatilities"][idx],
            sampled["returns"][idx],
            color="crimson",
            linewidth=2,
            label="Sampled efficient frontier",
        )
    markers = ["*", "X", "D", "o", "s"]
    for (label, point), marker in zip(named_points.items(), markers):
        ax.scatter(
            [point["volatility"]],
            [point["return"]],
            marker=marker,
            s=160,
            edgecolors="black",
            label=label,
            zorder=5,
        )
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised expected return")
    ax.set_title("Efficient frontier (synthetic data)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_equity_and_drawdown(
    curves: dict[str, np.ndarray], path: str | Path
) -> Path:
    """Equity curves (top) and drawdown of the first curve (bottom)."""
    if not curves:
        raise ValueError("at least one equity curve is required")
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    for label, equity in curves.items():
        ax_eq.plot(np.asarray(equity, dtype=float), label=label)
    ax_eq.set_ylabel("Portfolio value")
    ax_eq.set_title("Drift vs periodic rebalancing (synthetic data)")
    ax_eq.grid(True, alpha=0.3)
    ax_eq.legend(loc="best", fontsize=8)

    first_label, first_equity = next(iter(curves.items()))
    ax_dd.fill_between(
        np.arange(len(first_equity)),
        drawdown_series(np.asarray(first_equity, dtype=float)) * 100.0,
        0,
        color="crimson",
        alpha=0.5,
    )
    ax_dd.set_xlabel("Trading day")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_title(f"Drawdown: {first_label}", fontsize=10)
    ax_dd.grid(True, alpha=0.3)
    return _save(fig, path)
