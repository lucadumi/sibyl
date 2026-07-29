"""Sequence windowing and leak-free scaling for the neural volatility models.

Turns the flat supervised frame into ``[lookback, n_features]`` sequences and
handles normalization. Every statistic (feature and target mean/std) is fit on
training positions only, so nothing about the test period leaks into scaling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sibyl.features import FEATURE_COLS


@dataclass
class Scaler:
    """Standardize columns using precomputed mean/std (fit on train rows only)."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Scaler":
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        std = np.where(std < 1e-8, 1.0, std)  # guard constant columns
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


# Normalization recipes the ablation compares.
NORMALIZATIONS = ("standard", "log", "none")


@dataclass
class Normalizer:
    """A feature/target normalization recipe, fit on training rows only.

    The three kinds answer "does normalization matter, and does modelling vol in
    log space help?":

    * ``standard`` - z-score the features and the target (the default).
    * ``log`` - z-score the features, and regress the *log* target (volatility is
      positive and right-skewed, so log space is roughly symmetric); predictions
      are exponentiated back.
    * ``none`` - feed raw features and raw target, no scaling at all.
    """

    kind: str
    x_scaler: Optional[Scaler] = None
    y_scaler: Optional[Scaler] = None

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, kind: str = "standard") -> "Normalizer":
        if kind not in NORMALIZATIONS:
            raise ValueError(f"unknown normalization {kind!r}; choose from {list(NORMALIZATIONS)}")
        if kind == "none":
            return cls(kind=kind)
        y_fit = np.log(np.clip(y, 1e-8, None)) if kind == "log" else y
        return cls(
            kind=kind,
            x_scaler=Scaler.fit(X),
            y_scaler=Scaler.fit(np.asarray(y_fit, dtype=float).reshape(-1, 1)),
        )

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        return X if self.x_scaler is None else self.x_scaler.transform(X)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.y_scaler is None:
            return y
        if self.kind == "log":
            y = np.log(np.clip(y, 1e-8, None))
        return self.y_scaler.transform(y.reshape(-1, 1)).ravel()

    def inverse_y(self, z: np.ndarray) -> np.ndarray:
        """Map model output back to volatility units."""
        z = np.asarray(z, dtype=float)
        if self.y_scaler is None:
            return z
        out = self.y_scaler.inverse(z.reshape(-1, 1)).ravel()
        if self.kind == "log":
            out = np.exp(np.clip(out, -30.0, 30.0))  # guard exp overflow
        return out


def feature_matrix(frame: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> np.ndarray:
    """Return the ``[N, F]`` feature array, in ``FEATURE_COLS`` order by default.

    Passing ``columns`` selects a subset (and its order), which is what the
    feature ablation varies.
    """
    cols = list(FEATURE_COLS) if columns is None else list(columns)
    return frame[cols].to_numpy(dtype=float)


def make_windows(
    scaled: np.ndarray, positions: np.ndarray, lookback: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Build one sequence per usable position.

    For position ``p`` the window is ``scaled[p - lookback + 1 : p + 1]`` (shape
    ``[lookback, F]``), using only rows at or before ``p`` (strictly causal).
    Positions without ``lookback`` rows of history are skipped; the returned
    ``kept`` array reports which input positions produced a window so callers can
    align predictions and targets.
    """
    seqs = []
    kept = []
    for p in positions:
        start = p - lookback + 1
        if start < 0:
            continue
        seqs.append(scaled[start : p + 1])
        kept.append(p)
    if not seqs:
        return (
            np.empty((0, lookback, scaled.shape[1]), dtype=np.float32),
            np.array([], dtype=int),
        )
    return np.stack(seqs).astype(np.float32), np.asarray(kept, dtype=int)


def time_split(
    train_idx: np.ndarray, val_frac: float, embargo: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Split training positions into an earlier core and a later validation tail.

    The tail is the most recent ``val_frac`` of the training positions; an
    ``embargo`` gap is dropped between core and tail so a core label (which peeks
    ``embargo`` days ahead) cannot overlap the validation windows. This mirrors
    the outer backtest's anti-leakage discipline inside a single fold.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    n = len(train_idx)
    n_val = max(1, int(round(n * val_frac)))
    val = train_idx[n - n_val :]
    core = train_idx[: max(0, n - n_val - embargo)]
    return core, val
