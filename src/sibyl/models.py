"""PyTorch sequence models for volatility forecasting.

Both models read a ``[batch, lookback, n_features]`` window and emit one number
per window (the standardized next-month vol; the training code inverts the
scaling). They are deliberately small so refitting on all 53 folds stays cheap.
"""
from __future__ import annotations

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """Single-headed LSTM that regresses the last timestep to one value."""

    def __init__(
        self, n_features: int, hidden: int = 32, num_layers: int = 1, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRURegressor(nn.Module):
    """Lighter GRU counterpart of :class:`LSTMRegressor`."""

    def __init__(
        self, n_features: int, hidden: int = 32, num_layers: int = 1, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


ARCHITECTURES = {"lstm": LSTMRegressor, "gru": GRURegressor}
