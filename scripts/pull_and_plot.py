"""Pull one dataset, plot it, and sanity-check the forecasting target.

Usage:
    python scripts/pull_and_plot.py --ticker SPY --start 2010-01-01

Saves an overview figure (price / log return / realized vol) to
``results/plots/<ticker>_overview.png`` and prints summary statistics.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# Make ``src/`` importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402

from sibyl.data import build_dataset  # noqa: E402

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--vol-window", type=int, default=21)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = build_dataset(args.ticker, start=args.start, end=args.end, vol_window=args.vol_window)
    df_valid = df.dropna()

    print(f"Ticker: {args.ticker}")
    print(f"Rows: {len(df)}  (usable after warmup: {len(df_valid)})")
    print(f"Date range: {df.index.min().date()} .. {df.index.max().date()}")
    print(df[["log_return", "realized_vol"]].describe().round(6).to_string())

    out_dir = Path(__file__).resolve().parents[1] / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(df.index, df["close"], color="black", lw=0.8)
    axes[0].set_ylabel("Close")
    axes[0].set_title(
        f"{args.ticker}: price, daily log return, and "
        f"{args.vol_window}d realized vol (annualized)"
    )
    axes[1].plot(df.index, df["log_return"], color="tab:blue", lw=0.5)
    axes[1].set_ylabel("Log return")
    axes[2].plot(df.index, df["realized_vol"], color="tab:red", lw=0.8)
    axes[2].set_ylabel("Realized vol")
    axes[2].set_xlabel("Date")
    fig.tight_layout()

    out_path = out_dir / f"{args.ticker.lower()}_overview.png"
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot -> {out_path}")


if __name__ == "__main__":
    main()
