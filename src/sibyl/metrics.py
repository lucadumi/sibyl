"""Point-forecast error metrics for the volatility backtest.

All functions take 1-D numpy arrays that are already aligned and NaN-free; the
backtest layer is responsible for slicing and dropping missing rows.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _clean(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def directional_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, reference: np.ndarray
) -> float:
    """Fraction of steps where the predicted change direction matches reality.

    Direction is measured relative to ``reference`` (the current trailing vol
    level), so this answers "did we correctly call vol going up vs down from
    here". Steps where the true level is unchanged are ignored; a flat
    prediction on a real move counts as wrong.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    reference = np.asarray(reference, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(reference)
    true_dir = np.sign(y_true[mask] - reference[mask])
    pred_dir = np.sign(y_pred[mask] - reference[mask])
    moved = true_dir != 0
    if not np.any(moved):
        return float("nan")
    return float(np.mean(pred_dir[moved] == true_dir[moved]))


def summarize(
    y_true: np.ndarray, y_pred: np.ndarray, reference: Optional[np.ndarray] = None
) -> Dict[str, float]:
    out = {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred)}
    if reference is not None:
        out["dir_acc"] = directional_accuracy(y_true, y_pred, reference)
    return out
