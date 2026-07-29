"""Expanding-window walk-forward backtest.

The core discipline lives here:

* **Expanding window.** Each fold trains on everything up to a cutoff and tests
  on the next block, then the window grows. No single random split.
* **Embargo gap.** Because the target at time t peeks ``horizon`` days ahead, we
  drop ``embargo`` (= horizon) rows between the train cutoff and the test block
  so a training label can never overlap the test period. This is the single most
  important anti-leakage guard for overlapping-horizon targets.
* **Per-fold fitting.** Every predictor is re-created and re-fit on the training
  slice of each fold, so nothing learned on the future bleeds backward.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd

from sibyl.metrics import summarize

PredictorFactory = Callable[[], object]


def expanding_splits(
    n: int, initial: int, step: int, embargo: int
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) pairs for an expanding-window backtest."""
    test_start = initial
    while test_start < n:
        test_end = min(test_start + step, n)
        train_end = test_start - embargo  # exclusive; embargo rows are dropped
        if train_end > 30:  # need a usable training slice
            yield np.arange(0, train_end), np.arange(test_start, test_end)
        test_start = test_end


def run_backtest(
    frame: pd.DataFrame,
    predictors: Dict[str, PredictorFactory],
    initial: int = 756,
    step: int = 63,
    embargo: int = 21,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run every predictor across all folds.

    Returns ``(per_fold_metrics, predictions)`` where ``predictions`` is indexed
    by date with one column per model plus ``actual``.
    """
    records: List[dict] = []
    pred_frames: List[pd.DataFrame] = []
    target = frame["target"].to_numpy(dtype=float)
    reference_all = frame["current_level"].to_numpy(dtype=float)
    index = frame.index

    for k, (tr, te) in enumerate(
        expanding_splits(len(frame), initial=initial, step=step, embargo=embargo)
    ):
        y_test = target[te]
        reference = reference_all[te]

        fold_preds = {"actual": y_test}
        for name, factory in predictors.items():
            model = factory()
            model.fit(frame, tr)
            pred = np.asarray(model.predict(frame, te), dtype=float)
            fold_preds[name] = pred

            metrics = summarize(y_test, pred, reference=reference)
            metrics.update({"model": name, "fold": k, "n_test": len(te)})
            records.append(metrics)

        pred_frames.append(pd.DataFrame(fold_preds, index=index[te]))

    per_fold = pd.DataFrame.from_records(records)
    predictions = pd.concat(pred_frames) if pred_frames else pd.DataFrame()
    return per_fold, predictions


def aggregate(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-fold metrics to mean +/- std across folds (the honest spread)."""
    metric_cols = [c for c in ("rmse", "mae", "dir_acc") if c in per_fold.columns]
    agg = per_fold.groupby("model")[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    agg["folds"] = per_fold.groupby("model")["fold"].nunique()
    return agg.reset_index().sort_values("rmse_mean").reset_index(drop=True)


def paired_comparison(
    per_fold: pd.DataFrame, baseline: str = "har", metric: str = "rmse"
) -> pd.DataFrame:
    """Compare every model against one baseline fold by fold.

    A small gap between two mean scores is easy to over-read. Because every
    model is scored on the *same* folds, the sharper question is how often a
    model wins on a given fold and whether its average edge is big next to the
    fold-to-fold variation of that edge. Reports the win rate, the mean paired
    difference (positive means the model beats the baseline), and a paired
    t-statistic as a rough scale for the gap. Test blocks are disjoint, but the
    target horizon overlaps within a block, so treat the t-statistic as an
    indication rather than a formal test.
    """
    wide = per_fold.pivot(index="fold", columns="model", values=metric)
    if baseline not in wide.columns:
        return pd.DataFrame()
    rows = []
    for model in wide.columns:
        if model == baseline:
            continue
        diff = (wide[baseline] - wide[model]).dropna()  # positive = model is better
        n = len(diff)
        sd = float(diff.std(ddof=1)) if n > 1 else float("nan")
        t = float(diff.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan")
        rows.append(
            {
                "model": model,
                f"beats_{baseline}_pct": float((diff > 0).mean()),
                "mean_diff": float(diff.mean()),
                "diff_std": sd,
                "t_stat": t,
                "folds": n,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_diff", ascending=False).reset_index(drop=True)
