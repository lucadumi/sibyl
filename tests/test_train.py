"""Neural predictor: alignment, positivity, reproducibility, guard rails."""
import numpy as np
import pandas as pd
import pytest

from sibyl.train import TorchPredictor


def _frame(n=400):
    rng = np.random.RandomState(1)
    base = np.abs(np.cumsum(rng.randn(n)) * 0.01 + 0.15)
    cols = {
        "rv_d": np.abs(rng.randn(n)) * 0.1,
        "rv_w": np.abs(base + rng.randn(n) * 0.01),
        "rv_m": np.abs(base + rng.randn(n) * 0.01),
        "rv_q": np.abs(base + rng.randn(n) * 0.01),
        "rv_m_ma": np.abs(base + rng.randn(n) * 0.01),
        "current_level": base,
        "target": np.abs(base + rng.randn(n) * 0.02),
    }
    return pd.DataFrame(cols)


def test_predict_aligns_and_is_positive():
    f = _frame()
    te = np.arange(320, 380)
    p = TorchPredictor(max_epochs=5, seed=0).fit(f, np.arange(0, 300)).predict(f, te)
    assert p.shape == (len(te),)
    assert np.all(np.isfinite(p)) and np.all(p > 0)


def test_reproducible_with_same_seed():
    f = _frame()
    tr, te = np.arange(0, 300), np.arange(320, 380)
    a = TorchPredictor(max_epochs=5, seed=42).fit(f, tr).predict(f, te)
    b = TorchPredictor(max_epochs=5, seed=42).fit(f, tr).predict(f, te)
    assert np.allclose(a, b)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        TorchPredictor().predict(_frame(), np.arange(5))


def test_unknown_arch_raises():
    with pytest.raises(ValueError):
        TorchPredictor(arch="transformer")
