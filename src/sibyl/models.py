"""PyTorch sequence models for volatility forecasting.

All models read a ``[batch, lookback, n_features]`` window and emit one number
per window (the normalized next-month vol; the training code inverts the
transform). They are deliberately small so refitting on all 53 folds stays
cheap, and so an ablation grid finishes in minutes rather than hours.
"""
from __future__ import annotations

import math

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


def sinusoidal_encoding(length: int, dim: int) -> torch.Tensor:
    """Classic fixed sine/cosine position codes, shape ``[length, dim]``.

    Fixed (not learned) so the model works at any lookback the ablation throws at
    it without resizing a parameter table.
    """
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, dim, 2, dtype=torch.float32)
    denom = torch.exp(-math.log(10000.0) * i / dim)
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * denom)
    pe[:, 1::2] = torch.cos(pos * denom)[:, : dim // 2]
    return pe


class TransformerRegressor(nn.Module):
    """Small Transformer encoder over the lookback window.

    Where the RNNs compress history into one running state, self-attention can
    weight any day in the window directly, which is the point of trying it: a
    volatility spike 30 days ago should be reachable without being squeezed
    through 30 recurrent updates.

    Attention is deliberately *unmasked* across the window. That is safe because
    :func:`sibyl.windows.make_windows` builds each window from rows at or before
    the prediction position, so every timestep the model can attend to is
    already in the past. Only the last position's representation feeds the head.
    """

    def __init__(
        self,
        n_features: int,
        hidden: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        n_heads: int = 4,
        ff_mult: int = 2,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        if hidden % n_heads != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by n_heads ({n_heads})")
        self.input_proj = nn.Linear(n_features, hidden)
        self.register_buffer("pos", sinusoidal_encoding(max_len, hidden), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * ff_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pos.shape[0]:
            raise ValueError(
                f"lookback {x.shape[1]} exceeds max_len {self.pos.shape[0]}; "
                "rebuild the model with a larger max_len"
            )
        h = self.input_proj(x) + self.pos[: x.shape[1]].unsqueeze(0)
        h = self.encoder(h)
        return self.head(self.norm(h[:, -1, :])).squeeze(-1)


ARCHITECTURES = {
    "lstm": LSTMRegressor,
    "gru": GRURegressor,
    "transformer": TransformerRegressor,
}

# Per-architecture defaults. The Transformer wants a bit more depth and dropout
# than the RNNs to be competitive, so "the default settings" differ by model
# rather than forcing one shape onto all three.
DEFAULT_MODEL_KWARGS = {
    "lstm": {"hidden": 32, "num_layers": 1, "dropout": 0.0},
    "gru": {"hidden": 32, "num_layers": 1, "dropout": 0.0},
    "transformer": {"hidden": 32, "num_layers": 2, "dropout": 0.1, "n_heads": 4, "ff_mult": 2},
}


def build_model(arch: str, n_features: int, **overrides) -> nn.Module:
    """Instantiate ``arch`` with its defaults, overridden by any non-None kwargs."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown arch {arch!r}; choose from {list(ARCHITECTURES)}")
    kwargs = dict(DEFAULT_MODEL_KWARGS[arch])
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return ARCHITECTURES[arch](n_features=n_features, **kwargs)
