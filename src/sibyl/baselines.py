"""Baseline forecasters the deep model must beat.

Each baseline implements a tiny ``fit`` / ``predict`` interface over the
supervised frame produced by :func:`sibyl.features.make_supervised`, so the
backtest can treat every predictor (baseline or neural net) identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Predictor:
    """Minimal interface: fit on a training frame, predict on any frame."""

    name = "predictor"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Predictor":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class NaivePersistence(Predictor):
    """Predict next month's vol equals this month's trailing vol (last value)."""

    name = "naive"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["rv_m"].to_numpy(dtype=float)


class MovingAverageVol(Predictor):
    """Predict the smoothed (rolling-mean) trailing vol level."""

    name = "moving_avg"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["rv_m_ma"].to_numpy(dtype=float)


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

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HARModel":
        A = self._design(X)
        y = np.asarray(y, dtype=float)
        self.coef_, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("HARModel.predict called before fit")
        return self._design(X) @ self.coef_


# Name -> factory (fresh instance per fold so nothing leaks across folds).
DEFAULT_BASELINES = {
    NaivePersistence.name: NaivePersistence,
    MovingAverageVol.name: MovingAverageVol,
    HARModel.name: HARModel,
}
