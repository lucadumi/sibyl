"""Run the one-factor-at-a-time ablation grid for the neural volatility models.

Usage:
    python scripts/run_ablations.py --ticker SPY --start 2010-01-01
    python scripts/run_ablations.py --quick            # small grid, fast sanity run
    python scripts/run_ablations.py --seeds 3          # adds seed-to-seed spread

Holds a reference configuration fixed (LSTM, 20-day lookback, all features,
standardized target) and varies one knob at a time across four axes:
architecture, lookback, feature subset, and normalization. Every configuration is
scored by the same walk-forward backtest as the headline models.

Writes ``results/ablation_metrics.csv`` and
``results/plots/<ticker>_ablations.png``.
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

from sibyl.ablation import (  # noqa: E402
    ARCH_VALUES,
    BASE_CONFIG,
    FEATURE_VALUES,
    LOOKBACK_VALUES,
    NORMALIZATION_VALUES,
    build_grid,
    reference_rmse,
    run_grid,
    summarize_grid,
    unique_configs,
)
from sibyl.data import cached_dataset  # noqa: E402
from sibyl.features import make_supervised  # noqa: E402

warnings.filterwarnings("ignore")

QUICK_AXES = {
    "archs": ("lstm", "transformer"),
    "lookbacks": (10, 20, 40),
    "feature_sets": ("all", "har"),
    "normalizations": ("standard", "none"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--horizon", type=int, default=21, help="forecast horizon in days")
    p.add_argument("--initial", type=int, default=756, help="initial train size")
    p.add_argument("--step", type=int, default=63, help="test-block size per fold")
    p.add_argument("--epochs", type=int, default=80, help="max training epochs per fold")
    p.add_argument("--seed", type=int, default=1337, help="first seed")
    p.add_argument("--seeds", type=int, default=1, help="how many consecutive seeds to average")
    p.add_argument("--quick", action="store_true", help="trim every axis for a fast sanity run")
    p.add_argument("--no-cache", action="store_true", help="always re-download prices")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    embargo = args.horizon
    root = Path(__file__).resolve().parents[1]

    axes = QUICK_AXES if args.quick else {
        "archs": ARCH_VALUES,
        "lookbacks": LOOKBACK_VALUES,
        "feature_sets": FEATURE_VALUES,
        "normalizations": NORMALIZATION_VALUES,
    }
    raw = cached_dataset(
        args.ticker,
        start=args.start,
        end=args.end,
        vol_window=args.horizon,
        cache_dir=None if args.no_cache else root / "data" / "raw",
    )
    frame = make_supervised(raw, horizon=args.horizon)

    entries = build_grid(BASE_CONFIG, **axes)
    seeds = [args.seed + i for i in range(args.seeds)]
    n_runs = len(unique_configs(entries)) * len(seeds)
    print(f"Ticker: {args.ticker}  horizon: {args.horizon}d  rows: {len(frame)}")
    print(
        f"Reference config: {BASE_CONFIG.arch}, lookback {BASE_CONFIG.lookback}, "
        f"features {BASE_CONFIG.features}, norm {BASE_CONFIG.normalization}"
    )
    print(f"Training {n_runs} run(s) over {len(seeds)} seed(s):", flush=True)

    per_fold = run_grid(
        frame,
        entries,
        seeds=seeds,
        max_epochs=args.epochs,
        initial=args.initial,
        step=args.step,
        embargo=embargo,
    )
    table = summarize_grid(per_fold)
    har = reference_rmse(frame, initial=args.initial, step=args.step, embargo=embargo)

    cols = ["label", "rmse_mean", "rmse_std", "rmse_seed_std", "mae_mean", "dir_acc_mean"]
    for axis in table["axis"].unique():
        block = table[table["axis"] == axis]
        print(f"\n{axis} (sorted by RMSE, lower is better):")
        print(block[cols].to_string(index=False))
    if har is not None:
        print(f"\nHAR baseline RMSE for reference: {har:.5f}")

    results_dir = root / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "ablation_metrics.csv"
    table.to_csv(out_csv, index=False)

    out_png = plots_dir / f"{args.ticker.lower()}_ablations.png"
    plot_ablations(table, har, args.ticker, out_png)
    print(f"\nSaved metrics -> {out_csv}")
    print(f"Saved plot    -> {out_png}")


def plot_ablations(table, har, ticker: str, out_path: Path) -> None:
    """One panel per axis: mean RMSE per setting, against the HAR bar."""
    axes_names = list(table["axis"].unique())
    n = len(axes_names)
    fig, grid = plt.subplots(1, n, figsize=(4.2 * n, 4.4), sharey=False)
    grid = [grid] if n == 1 else list(grid)

    values = list(table["rmse_mean"]) + ([har] if har is not None else [])
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.15, 1e-4)

    for ax, axis in zip(grid, axes_names):
        block = table[table["axis"] == axis].sort_values("rmse_mean", ascending=False)
        err = block["rmse_seed_std"].fillna(0.0) if block["seeds"].max() > 1 else None
        ax.barh(block["label"], block["rmse_mean"], xerr=err, color="#4C72B0", height=0.6)
        if har is not None:
            ax.axvline(har, color="#C44E52", ls="--", lw=1.2, label=f"HAR ({har:.4f})")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(axis)
        ax.set_xlabel("mean RMSE across folds")
    fig.suptitle(
        f"{ticker}: one-factor-at-a-time ablations (lower RMSE is better; "
        "x-axis is zoomed, bars do not start at zero)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


if __name__ == "__main__":
    main()
