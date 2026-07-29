"""Run the walk-forward backtest of the baselines on one instrument.

Usage:
    python scripts/run_backtest.py --ticker SPY --start 2010-01-01

Prints a mean +/- std results table (RMSE, MAE, directional accuracy across
folds), writes it to ``results/backtest_metrics.csv``, and saves a
predictions-vs-actual plot to ``results/plots/<ticker>_backtest.png``.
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

from sibyl.backtest import aggregate, paired_comparison, run_backtest  # noqa: E402
from sibyl.baselines import DEFAULT_BASELINES  # noqa: E402
from sibyl.data import cached_dataset  # noqa: E402
from sibyl.features import make_supervised  # noqa: E402

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--horizon", type=int, default=21, help="forecast horizon in days")
    p.add_argument("--initial", type=int, default=756, help="initial train size")
    p.add_argument("--step", type=int, default=63, help="test-block size per fold")
    p.add_argument("--deep", action="store_true", help="include the neural models")
    p.add_argument(
        "--archs",
        default="lstm,gru,transformer",
        help="comma-separated architectures to run with --deep",
    )
    p.add_argument("--lookback", type=int, default=20, help="sequence length for neural models")
    p.add_argument("--epochs", type=int, default=80, help="max training epochs per fold")
    p.add_argument("--seed", type=int, default=1337, help="seed for the neural models")
    p.add_argument("--no-cache", action="store_true", help="always re-download prices")
    return p.parse_args()


def build_predictors(args: argparse.Namespace) -> dict:
    predictors = dict(DEFAULT_BASELINES)
    if args.deep:
        from sibyl.train import TorchPredictor  # local import: torch only needed with --deep

        def make(arch: str):
            return lambda: TorchPredictor(
                arch=arch,
                name=arch,
                lookback=args.lookback,
                max_epochs=args.epochs,
                seed=args.seed,
            )

        for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
            predictors[arch] = make(arch)
    return predictors


def main() -> None:
    args = parse_args()
    embargo = args.horizon  # drop exactly the overlap between train label and test
    root = Path(__file__).resolve().parents[1]

    raw = cached_dataset(
        args.ticker,
        start=args.start,
        end=args.end,
        vol_window=args.horizon,
        cache_dir=None if args.no_cache else root / "data" / "raw",
    )
    frame = make_supervised(raw, horizon=args.horizon)

    predictors = build_predictors(args)
    per_fold, preds = run_backtest(
        frame, predictors, initial=args.initial, step=args.step, embargo=embargo
    )
    table = aggregate(per_fold)

    n_folds = int(per_fold["fold"].nunique())
    print(f"Ticker: {args.ticker}  horizon: {args.horizon}d  folds: {n_folds}")
    print(f"Test range: {preds.index.min().date()} .. {preds.index.max().date()}")
    print("\nWalk-forward results (mean +/- std across folds):")
    print(table.to_string(index=False))

    paired = paired_comparison(per_fold, baseline="har")
    if not paired.empty:
        print("\nFold-by-fold vs HAR (positive mean_diff = better than HAR):")
        print(paired.to_string(index=False))

    results_dir = root / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "backtest_metrics.csv", index=False)
    per_fold.to_csv(results_dir / "backtest_folds.csv", index=False)
    preds.round(6).to_csv(results_dir / "backtest_predictions.csv")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(preds.index, preds["actual"], color="black", lw=1.2, label="actual")
    styles = {
        "naive": ":",
        "moving_avg": "--",
        "har": "-",
        "lstm": "-",
        "gru": "-.",
        "transformer": "-",
    }
    for name in preds.columns:
        if name == "actual":
            continue
        ax.plot(preds.index, preds[name], lw=0.9, ls=styles.get(name, "-"), label=name)
    ax.set_title(f"{args.ticker}: forward {args.horizon}d realized vol, walk-forward baselines")
    ax.set_ylabel("Annualized realized vol")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path = plots_dir / f"{args.ticker.lower()}_backtest.png"
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved metrics -> {results_dir / 'backtest_metrics.csv'}")
    print(f"Saved folds   -> {results_dir / 'backtest_folds.csv'}")
    print(f"Saved preds   -> {results_dir / 'backtest_predictions.csv'}")
    print(f"Saved plot    -> {out_path}")


if __name__ == "__main__":
    main()
