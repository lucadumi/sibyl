"""Training loop and backtest adapter for the neural volatility models.

:class:`TorchPredictor` implements the same ``(frame, idx)`` interface as the
baselines, so the walk-forward backtest treats an LSTM exactly like HAR. It
refits from scratch on each fold with:

* feature and target normalization fit on the training positions only,
* a time-ordered validation tail (with an inner embargo) for early stopping,
* fixed seeds so a fold's result is reproducible.

The knobs the ablation varies (architecture, lookback, feature subset,
normalization) are all constructor arguments, so one class covers the whole grid.
"""
from __future__ import annotations

import random
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from sibyl.baselines import Predictor
from sibyl.features import FEATURE_COLS
from sibyl.models import ARCHITECTURES, build_model
from sibyl.windows import NORMALIZATIONS, Normalizer, feature_matrix, make_windows, time_split


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch so a fit is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TorchPredictor(Predictor):
    """A sequence neural net wrapped in the baseline ``fit`` / ``predict`` API."""

    def __init__(
        self,
        arch: str = "lstm",
        name: Optional[str] = None,
        lookback: int = 20,
        feature_cols: Optional[Sequence[str]] = None,
        normalization: str = "standard",
        hidden: Optional[int] = None,
        num_layers: Optional[int] = None,
        dropout: Optional[float] = None,
        model_kwargs: Optional[dict] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        max_epochs: int = 80,
        patience: int = 10,
        batch_size: int = 64,
        val_frac: float = 0.15,
        embargo: int = 21,
        seed: int = 1337,
        device: str = "cpu",
    ) -> None:
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown arch {arch!r}; choose from {list(ARCHITECTURES)}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(
                f"unknown normalization {normalization!r}; choose from {list(NORMALIZATIONS)}"
            )
        self.arch = arch
        self.name = name or arch
        self.lookback = lookback
        self.feature_cols = list(feature_cols) if feature_cols else list(FEATURE_COLS)
        self.normalization = normalization
        self.hidden = hidden
        self.num_layers = num_layers
        self.dropout = dropout
        self.model_kwargs = dict(model_kwargs or {})
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.val_frac = val_frac
        self.embargo = embargo
        self.seed = seed
        self.device = device

        self._model: Optional[nn.Module] = None
        self._norm: Optional[Normalizer] = None

    def fit(self, frame: pd.DataFrame, train_idx: np.ndarray) -> "TorchPredictor":
        set_seed(self.seed)
        train_idx = np.asarray(train_idx, dtype=int)
        X = feature_matrix(frame, self.feature_cols)
        y = frame["target"].to_numpy(dtype=float)

        # Normalize using training rows only, then apply everywhere (no test leakage).
        self._norm = Normalizer.fit(X[train_idx], y[train_idx], kind=self.normalization)
        Xs = self._norm.transform_x(X).astype(np.float32)

        core_idx, val_idx = time_split(train_idx, self.val_frac, self.embargo)
        Xc, kc = make_windows(Xs, core_idx, self.lookback)
        Xv, kv = make_windows(Xs, val_idx, self.lookback)
        yc = self._norm.transform_y(y[kc]).astype(np.float32)
        yv = self._norm.transform_y(y[kv]).astype(np.float32)

        model = build_model(
            self.arch,
            n_features=X.shape[1],
            hidden=self.hidden,
            num_layers=self.num_layers,
            dropout=self.dropout,
            **self.model_kwargs,
        ).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        Xc_t = torch.from_numpy(Xc).to(self.device)
        yc_t = torch.from_numpy(yc).to(self.device)
        Xv_t = torch.from_numpy(Xv).to(self.device)
        yv_t = torch.from_numpy(yv).to(self.device)

        best_val = float("inf")
        best_state = None
        bad = 0
        n = Xc_t.shape[0]
        for _ in range(self.max_epochs):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                b = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(model(Xc_t[b]), yc_t[b])
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                if Xv_t.shape[0] > 0:
                    vloss = float(loss_fn(model(Xv_t), yv_t))
                else:
                    vloss = float(loss_fn(model(Xc_t), yc_t))
            if vloss < best_val - 1e-6:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        self._model = model
        return self

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        if self._model is None or self._norm is None:
            raise RuntimeError("TorchPredictor.predict called before fit")
        idx = np.asarray(idx, dtype=int)
        Xs = self._norm.transform_x(feature_matrix(frame, self.feature_cols)).astype(np.float32)
        seqs, kept = make_windows(Xs, idx, self.lookback)

        out = np.full(len(idx), np.nan, dtype=float)
        if len(kept) == 0:
            return out
        self._model.eval()
        with torch.no_grad():
            z = self._model(torch.from_numpy(seqs).to(self.device)).cpu().numpy()
        preds = np.clip(self._norm.inverse_y(z), 1e-4, None)  # vol is positive

        pos_to_pred = dict(zip(kept.tolist(), preds.tolist()))
        for i, p in enumerate(idx.tolist()):
            if p in pos_to_pred:
                out[i] = pos_to_pred[p]
        return out
