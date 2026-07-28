"""Sequence windowing and leak-free scaling for the neural volatility models.

Turns the flat supervised frame into ``[lookback, n_features]`` sequences and
handles normalization. Every statistic (feature and target mean/std) is fit on
training positions only, so nothing about the test period leaks into scaling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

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


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Return the ``[N, F]`` feature array in canonical ``FEATURE_COLS`` order."""
    return frame[list(FEATURE_COLS)].to_numpy(dtype=float)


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
