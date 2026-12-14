"""Command-line interface: generate / metrics / frontier / rebalance / plot.

Every command works on the same seeded synthetic universe, so results are
reproducible: ``--seed`` and ``--days`` fully determine the price history.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .frontier import (
    equal_weights,
    global_minimum_variance_weights,
    pareto_frontier,
    portfolio_point,
    random_portfolios,
)
from .metrics import (
    correlation_matrix,
    covariance_matrix,
    metrics_summary,
    normalize_weights,
    portfolio_returns,
    simple_returns,
)
from .plotting import plot_equity_and_drawdown, plot_frontier
from .prices import default_correlation, default_universe, generate_prices
from .rebalance import simulate_rebalancing


def _history(args: argparse.Namespace):
    assets = default_universe()
    prices = generate_prices(assets, default_correlation(), n_days=args.days, seed=args.seed)
    return assets, prices


def _parse_weights(text: str | None, n_assets: int) -> np.ndarray:
    if text is None:
        return equal_weights(n_assets)
    try:
        weights = np.array([float(x) for x in text.split(",")], dtype=float)
    except ValueError as exc:
        raise SystemExit(f"--weights must be comma-separated numbers: {exc}") from exc
    if weights.size != n_assets:
        raise SystemExit(f"--weights needs {n_assets} values, got {weights.size}")
    if np.any(weights < 0):
        raise SystemExit("--weights must be non-negative in this CLI")
    return normalize_weights(weights)


def _fmt_weights(names: list[str], weights: np.ndarray) -> str:
    return ", ".join(f"{n}={w:.3f}" for n, w in zip(names, weights))


def cmd_generate(args: argparse.Namespace) -> int:
    assets, prices = _history(args)
    print(f"Synthetic GBM history: {args.days} trading days, seed={args.seed}")
    print(f"{'asset':<8} {'mu':>6} {'sigma':>6} {'S0':>8} {'S_final':>10} {'total_ret':>10}")
    for i, asset in enumerate(assets):
        total = prices[-1, i] / prices[0, i] - 1.0
        print(
            f"{asset.name:<8} {asset.mu:>6.2f} {asset.sigma:>6.2f} "
            f"{prices[0, i]:>8.2f} {prices[-1, i]:>10.2f} {total:>10.2%}"
        )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["day"] + [a.name for a in assets])
            for day, row in enumerate(prices):
                writer.writerow([day] + [f"{v:.6f}" for v in row])
        print(f"Wrote {out} ({prices.shape[0]} rows)")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    assets, prices = _history(args)
    returns = simple_returns(prices)
    weights = _parse_weights(args.weights, len(assets))
    port = portfolio_returns(returns, weights)
    summary = metrics_summary(port, risk_free_annual=args.risk_free)
    print(f"Weights: {_fmt_weights([a.name for a in assets], weights)}")
    print(f"Risk-free rate (annual): {args.risk_free:.2%}")
    labels = {
        "annualised_return": "Annualised return",
        "annualised_volatility": "Annualised volatility",
        "sharpe_ratio": "Sharpe ratio",
        "sortino_ratio": "Sortino ratio",
        "max_drawdown": "Max drawdown",
        "var_95_historical": "VaR 95% historical (daily)",
        "var_99_historical": "VaR 99% historical (daily)",
        "var_95_parametric": "VaR 95% parametric (daily)",
        "var_99_parametric": "VaR 99% parametric (daily)",
    }
    for key, label in labels.items():
        value = summary[key]
        shown = f"{value:.4f}" if "ratio" in key else f"{value:.2%}"
        print(f"{label:<32} {shown}")
    corr = correlation_matrix(returns)
    print("Sample correlation matrix:")
    print("        " + " ".join(f"{a.name:>7}" for a in assets))
    for asset, row in zip(assets, corr):
        print(f"{asset.name:<8}" + " ".join(f"{v:>7.2f}" for v in row))
    return 0


def _frontier_inputs(args: argparse.Namespace):
    assets, prices = _history(args)
    returns = simple_returns(prices)
    mu = np.array([a.mu for a in assets])  # model expected returns
    cov = covariance_matrix(returns, annualise=True)  # sample covariance
    return assets, prices, mu, cov


def cmd_frontier(args: argparse.Namespace) -> int:
    assets, _prices, mu, cov = _frontier_inputs(args)
    names = [a.name for a in assets]
    sampled = random_portfolios(mu, cov, n_samples=args.samples, seed=args.seed,
                                risk_free_annual=args.risk_free)
    frontier_idx = pareto_frontier(sampled["returns"], sampled["volatilities"])

    gmv_w = global_minimum_variance_weights(cov)
    gmv = portfolio_point(gmv_w, mu, cov)
    eq_w = equal_weights(len(assets))
    eq = portfolio_point(eq_w, mu, cov)
    best = int(np.argmax(sampled["sharpe"]))

    print(f"Sampled {args.samples} long-only portfolios (Dirichlet, seed={args.seed}); "
          f"{len(frontier_idx)} on the sampled efficient frontier.")
    print(f"Equal weight : return={eq['return']:.2%}  vol={eq['volatility']:.2%}  "
          f"weights: {_fmt_weights(names, eq_w)}")
    print(f"GMV (closed form, unconstrained): return={gmv['return']:.2%}  "
          f"vol={gmv['volatility']:.2%}")
    print(f"  weights: {_fmt_weights(names, gmv_w)}")
    if np.any(gmv_w < 0):
        print("  note: negative GMV weights imply short positions (unconstrained solution).")
    print(f"Max-Sharpe sample: return={sampled['returns'][best]:.2%}  "
          f"vol={sampled['volatilities'][best]:.2%}  sharpe={sampled['sharpe'][best]:.3f}")
    print(f"  weights: {_fmt_weights(names, sampled['weights'][best])}")
    return 0


def cmd_rebalance(args: argparse.Namespace) -> int:
    assets, prices = _history(args)
    weights = _parse_weights(args.weights, len(assets))
    drift = simulate_rebalancing(prices, weights, rebalance_every=None,
                                 cost_bps=args.cost_bps, initial_value=args.initial)
    periodic = simulate_rebalancing(prices, weights, rebalance_every=args.every,
                                    cost_bps=args.cost_bps, initial_value=args.initial)
    free = simulate_rebalancing(prices, weights, rebalance_every=args.every,
                                cost_bps=0.0, initial_value=args.initial)
    print(f"Initial value {args.initial:,.2f}, target weights: "
          f"{_fmt_weights([a.name for a in assets], weights)}")
    print(f"Drift (buy & hold)        final={drift.final_value:,.2f}  "
          f"costs={drift.total_costs:,.2f}  rebalances={drift.n_rebalances}")
    print(f"Rebalance every {args.every}d, {args.cost_bps:g} bps  "
          f"final={periodic.final_value:,.2f}  costs={periodic.total_costs:,.2f}  "
          f"turnover={periodic.total_turnover:.3f}  rebalances={periodic.n_rebalances}")
    print(f"Rebalance every {args.every}d, 0 bps      "
          f"final={free.final_value:,.2f}  (cost drag = {free.final_value - periodic.final_value:,.2f})")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    assets, prices, mu, cov = _frontier_inputs(args)
    sampled = random_portfolios(mu, cov, n_samples=args.samples, seed=args.seed,
                                risk_free_annual=args.risk_free)
    frontier_idx = pareto_frontier(sampled["returns"], sampled["volatilities"])
    gmv_w = global_minimum_variance_weights(cov)
    best = int(np.argmax(sampled["sharpe"]))
    named = {
        "Equal weight": portfolio_point(equal_weights(len(assets)), mu, cov),
        "GMV (unconstrained)": portfolio_point(gmv_w, mu, cov),
        "Max-Sharpe sample": {
            "return": float(sampled["returns"][best]),
            "volatility": float(sampled["volatilities"][best]),
        },
    }
    out_dir = Path(args.out_dir)
    frontier_path = plot_frontier(sampled, frontier_idx, named, out_dir / "frontier.png")

    weights = equal_weights(len(assets))
    drift = simulate_rebalancing(prices, weights, rebalance_every=None,
                                 cost_bps=args.cost_bps, initial_value=args.initial)
    periodic = simulate_rebalancing(prices, weights, rebalance_every=args.every,
                                    cost_bps=args.cost_bps, initial_value=args.initial)
    equity_path = plot_equity_and_drawdown(
        {
            f"Rebalance every {args.every}d ({args.cost_bps:g} bps)": periodic.equity,
            "Drift (buy & hold)": drift.equity,
        },
        out_dir / "equity_drawdown.png",
    )
    print(f"Wrote {frontier_path}")
    print(f"Wrote {equity_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portfolio-lab",
        description="Investment portfolio analytics on seeded synthetic GBM data. "
                    "Educational only -- not investment advice.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
        p.add_argument("--days", type=int, default=756,
                       help="trading days to simulate (default 756 = 3 years)")

    p = sub.add_parser("generate", help="show the synthetic price history summary")
    common(p)
    p.add_argument("--output", help="optional CSV path for the full price history")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("metrics", help="risk metrics for a weighted portfolio")
    common(p)
    p.add_argument("--weights", help="comma-separated weights (default: equal weight)")
    p.add_argument("--risk-free", type=float, default=0.02, help="annual risk-free rate")
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("frontier", help="efficient frontier + GMV portfolio")
    common(p)
    p.add_argument("--samples", type=int, default=5000, help="Dirichlet samples")
    p.add_argument("--risk-free", type=float, default=0.02, help="annual risk-free rate")
    p.set_defaults(func=cmd_frontier)

    p = sub.add_parser("rebalance", help="drift vs periodic rebalancing with costs")
    common(p)
    p.add_argument("--weights", help="comma-separated target weights (default: equal)")
    p.add_argument("--every", type=int, default=21, help="rebalance every N trading days")
    p.add_argument("--cost-bps", type=float, default=10.0, help="transaction cost in bps")
    p.add_argument("--initial", type=float, default=10_000.0, help="initial value")
    p.set_defaults(func=cmd_rebalance)

    p = sub.add_parser("plot", help="save frontier + equity/drawdown PNG plots")
    common(p)
    p.add_argument("--out-dir", default="plots", help="output directory (default plots/)")
    p.add_argument("--samples", type=int, default=5000, help="Dirichlet samples")
    p.add_argument("--risk-free", type=float, default=0.02, help="annual risk-free rate")
    p.add_argument("--every", type=int, default=21, help="rebalance every N trading days")
    p.add_argument("--cost-bps", type=float, default=10.0, help="transaction cost in bps")
    p.add_argument("--initial", type=float, default=10_000.0, help="initial value")
    p.set_defaults(func=cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
