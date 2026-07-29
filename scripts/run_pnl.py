"""Score the walk-forward forecasts as a cost-aware volatility-targeting strategy.

Usage:
    python scripts/run_backtest.py --ticker SPY --start 2010-01-01 --deep   # produces predictions
    python scripts/run_pnl.py --ticker SPY --start 2010-01-01

RMSE says which forecast is closest to the truth. It does not say whether the
difference is worth anything after trading costs. This script takes the
out-of-sample predictions saved by ``run_backtest.py``, sizes a SPY position at
``target_vol / forecast``, charges for turnover, and reports risk-adjusted
performance against two null hypotheses: buy-and-hold (never rescale) and an
oracle that sizes on the realized future volatility.

Writes ``results/pnl_metrics.csv``, ``results/pnl_cost_sensitivity.csv`` and
``results/plots/<ticker>_pnl.png``.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from sibyl.data import cached_dataset  # noqa: E402
from sibyl.pnl import (  # noqa: E402
    DEFAULT_COST_BPS,
    cost_sensitivity,
    evaluate,
    significance_vs_buy_and_hold,
    simple_returns,
    strategy_returns,
    vol_target_position,
)

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--horizon", type=int, default=21, help="forecast horizon in days")
    p.add_argument("--target-vol", type=float, default=0.15, help="annualized risk target")
    p.add_argument(
        "--cost-bps", type=float, default=DEFAULT_COST_BPS, help="cost per unit of turnover"
    )
    p.add_argument("--max-leverage", type=float, default=2.0, help="cap on position size")
    p.add_argument(
        "--financing-bps",
        type=float,
        default=0.0,
        help="annual rate charged on borrowed exposure",
    )
    p.add_argument("--no-cache", action="store_true", help="always re-download prices")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    preds_path = results_dir / "backtest_predictions.csv"
    if not preds_path.exists():
        raise SystemExit(
            f"missing {preds_path}. Run scripts/run_backtest.py --deep first to "
            "generate out-of-sample predictions."
        )

    preds = pd.read_csv(preds_path, index_col=0, parse_dates=True)
    raw = cached_dataset(
        args.ticker,
        start=args.start,
        end=args.end,
        vol_window=args.horizon,
        cache_dir=None if args.no_cache else root / "data" / "raw",
    )
    asset_return = simple_returns(raw["close"]).reindex(preds.index)

    table = evaluate(
        preds,
        asset_return,
        target_vol=args.target_vol,
        cost_bps=args.cost_bps,
        max_leverage=args.max_leverage,
        financing_bps=args.financing_bps,
    )
    sens = cost_sensitivity(
        preds,
        asset_return,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        financing_bps=args.financing_bps,
    )

    print(f"Ticker: {args.ticker}  target vol: {args.target_vol:.0%}  cost: {args.cost_bps} bps")
    print(f"Out-of-sample: {preds.index.min().date()} .. {preds.index.max().date()}")
    print("\nVolatility-targeting performance (net of costs, sorted by Sharpe):")
    cols = [
        "strategy",
        "sharpe",
        "ann_return",
        "ann_vol",
        "vol_target_miss",
        "max_drawdown",
        "ann_turnover",
        "cost_drag",
        "avg_leverage",
    ]
    print(table[cols].round(4).to_string(index=False))

    print("\nNet Sharpe vs trading cost (bps per unit turnover):")
    print(sens.round(3).to_string())

    sig = significance_vs_buy_and_hold(
        preds,
        asset_return,
        target_vol=args.target_vol,
        cost_bps=args.cost_bps,
        max_leverage=args.max_leverage,
        financing_bps=args.financing_bps,
        n_boot=args.n_boot,
    )
    print("\nSharpe gap vs buy-and-hold (paired block bootstrap, 95% interval):")
    print(sig.round(3).to_string(index=False))

    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "pnl_metrics.csv", index=False)
    sens.to_csv(results_dir / "pnl_cost_sensitivity.csv")
    sig.to_csv(results_dir / "pnl_significance.csv", index=False)

    out_png = plots_dir / f"{args.ticker.lower()}_pnl.png"
    plot_pnl(preds, asset_return, table, args, out_png)
    print(f"\nSaved metrics -> {results_dir / 'pnl_metrics.csv'}")
    print(f"Saved costs   -> {results_dir / 'pnl_cost_sensitivity.csv'}")
    print(f"Saved signif  -> {results_dir / 'pnl_significance.csv'}")
    print(f"Saved plot    -> {out_png}")


def plot_pnl(preds, asset_return, table, args, out_path: Path) -> None:
    """Equity curves plus how Sharpe decays as trading gets more expensive."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    order = list(table["strategy"])
    for name in order:
        if name == "buy_and_hold":
            pos = pd.Series(1.0, index=preds.index)
        else:
            source = preds["actual"] if name == "oracle" else preds[name]
            pos = vol_target_position(source, args.target_vol, args.max_leverage)
        parts = strategy_returns(pos, asset_return, args.cost_bps, args.financing_bps)
        equity = (1.0 + parts["net"]).cumprod()
        style = {"buy_and_hold": "--", "oracle": ":"}.get(name, "-")
        width = 1.8 if name in ("buy_and_hold", "oracle") else 1.1
        ax1.plot(equity.index, equity, ls=style, lw=width, label=name)
    ax1.set_yscale("log")
    ax1.set_title(f"{args.ticker}: equity curves, net of {args.cost_bps} bps")
    ax1.set_ylabel("Growth of 1 (log scale)")
    ax1.legend(loc="upper left", fontsize=8)

    sens = cost_sensitivity(
        preds,
        asset_return,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        financing_bps=args.financing_bps,
    )
    for name in sens.index:
        style = {"buy_and_hold": "--", "oracle": ":"}.get(name, "-")
        ax2.plot(sens.columns, sens.loc[name], ls=style, marker="o", ms=3, label=name)
    ax2.set_title("Net Sharpe vs trading cost")
    ax2.set_xlabel("cost (bps per unit turnover)")
    ax2.set_ylabel("Net Sharpe")
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


if __name__ == "__main__":
    main()
