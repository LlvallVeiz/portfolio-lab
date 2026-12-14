"""Rebalancing simulation with transaction costs.

Two strategies are compared on the same price history:

* **Drift (buy and hold):** allocate once at day 0, never trade again.
  Weights drift with relative performance.
* **Periodic rebalance:** every ``rebalance_every`` trading days, trade
  back to the target weights.  Trading costs ``cost_bps`` basis points
  (1 bp = 0.01%) of the *traded notional* ``sum |target$ - current$|``;
  the cost is deducted from the portfolio value at the rebalance close,
  and the remaining value is allocated at target weights.

No cost is charged on the initial allocation (both strategies start
fully invested), so any final-value gap between periodic-with-costs and
periodic-zero-cost is purely the drag of rebalancing trades.  Taxes,
slippage, spreads beyond the flat bps charge, and fractional-share
limits are ignored -- this is an educational model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import normalize_weights


@dataclass
class RebalanceResult:
    equity: np.ndarray            # portfolio value each day, incl. day 0
    final_value: float
    total_costs: float            # currency units paid in transaction costs
    total_turnover: float         # sum of traded notional / value at trade
    n_rebalances: int
    final_weights: np.ndarray


def simulate_rebalancing(
    prices: np.ndarray,
    target_weights: np.ndarray,
    rebalance_every: int | None = 21,
    cost_bps: float = 10.0,
    initial_value: float = 10_000.0,
) -> RebalanceResult:
    """Simulate drift (``rebalance_every=None``) or periodic rebalancing.

    ``prices`` is ``(days, assets)`` including day 0.  Rebalances happen
    at the close of days ``rebalance_every, 2*rebalance_every, ...``
    (skipping the final day, where trading would be pointless).
    """
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[0] < 2:
        raise ValueError("prices must be 2-D with at least 2 rows")
    if np.any(prices <= 0):
        raise ValueError("prices must be positive")
    if rebalance_every is not None and rebalance_every < 1:
        raise ValueError("rebalance_every must be >= 1 or None")
    if cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")
    if initial_value <= 0:
        raise ValueError("initial_value must be > 0")

    target = normalize_weights(target_weights, prices.shape[1])
    n_days = prices.shape[0]

    shares = initial_value * target / prices[0]
    equity = np.empty(n_days, dtype=float)
    equity[0] = initial_value
    total_costs = 0.0
    total_turnover = 0.0
    n_rebalances = 0

    for day in range(1, n_days):
        holdings = shares * prices[day]
        value = float(holdings.sum())
        is_rebalance_day = (
            rebalance_every is not None
            and day % rebalance_every == 0
            and day < n_days - 1
        )
        if is_rebalance_day:
            trades = value * target - holdings
            traded_notional = float(np.abs(trades).sum())
            cost = traded_notional * cost_bps / 10_000.0
            total_costs += cost
            total_turnover += traded_notional / value if value > 0 else 0.0
            n_rebalances += 1
            value -= cost
            shares = value * target / prices[day]
        equity[day] = value

    final_holdings = shares * prices[-1]
    final_value = float(final_holdings.sum())
    final_weights = final_holdings / final_value if final_value > 0 else target.copy()
    return RebalanceResult(
        equity=equity,
        final_value=final_value,
        total_costs=total_costs,
        total_turnover=total_turnover,
        n_rebalances=n_rebalances,
        final_weights=final_weights,
    )
