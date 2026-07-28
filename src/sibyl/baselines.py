"""Baseline forecasters the deep model must beat.

Each baseline implements a tiny ``fit`` / ``predict`` interface over the full
supervised frame produced by :func:`sibyl.features.make_supervised` plus integer
row positions. Working on positions (rather than pre-sliced frames) lets a
sequence model reach back for history while baselines stay one-liners, so the
backtest can treat every predictor (baseline or neural net) identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Predictor:
    """Minimal interface: fit on training positions, predict on any positions.

    ``frame`` is the whole supervised table and ``idx`` is an integer position
    array into it. A predictor reads only the rows it is given (and, for sequence
    models, earlier rows as backward context), never rows in the future of ``p``.
    """

    name = "predictor"

    def fit(self, frame: pd.DataFrame, train_idx: np.ndarray) -> "Predictor":
        return self

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class NaivePersistence(Predictor):
    """Predict next month's vol equals this month's trailing vol (last value)."""

    name = "naive"

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        return frame["rv_m"].to_numpy(dtype=float)[idx]


class MovingAverageVol(Predictor):
    """Predict the smoothed (rolling-mean) trailing vol level."""

    name = "moving_avg"

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        return frame["rv_m_ma"].to_numpy(dtype=float)[idx]


class HARModel(Predictor):
    """Classical Heterogeneous AutoRegressive model for realized volatility.

    OLS of forward vol on daily / weekly / monthly trailing vol. Fit fresh on
    each training fold (via :meth:`fit`), never on data that overlaps the test
    window.
    """

    name = "har"
    components = ("rv_d", "rv_w", "rv_m")

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        cols = X[list(self.components)].to_numpy(dtype=float)
        intercept = np.ones((cols.shape[0], 1))
        return np.hstack([intercept, cols])

    def fit(self, frame: pd.DataFrame, train_idx: np.ndarray) -> "HARModel":
        X = frame.iloc[train_idx]
        y = frame["target"].to_numpy(dtype=float)[train_idx]
        A = self._design(X)
        self.coef_, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("HARModel.predict called before fit")
        return self._design(frame.iloc[idx]) @ self.coef_


# Name -> factory (fresh instance per fold so nothing leaks across folds).
DEFAULT_BASELINES = {
    NaivePersistence.name: NaivePersistence,
    MovingAverageVol.name: MovingAverageVol,
    HARModel.name: HARModel,
}
