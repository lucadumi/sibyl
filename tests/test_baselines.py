"""Baselines under the (frame, idx) interface."""
import numpy as np
import pandas as pd

from sibyl.baselines import HARModel, MovingAverageVol, NaivePersistence


def _frame(n=80):
    rng = np.random.RandomState(0)
    cols = ["rv_d", "rv_w", "rv_m", "rv_q", "rv_m_ma", "current_level", "target"]
    return pd.DataFrame({c: rng.rand(n) for c in cols})


def test_naive_predicts_rv_m():
    f = _frame()
    idx = np.arange(10, 20)
    p = NaivePersistence().fit(f, np.arange(10)).predict(f, idx)
    assert np.allclose(p, f["rv_m"].to_numpy()[idx])


def test_moving_avg_predicts_rv_m_ma():
    f = _frame()
    idx = np.arange(5, 15)
    p = MovingAverageVol().predict(f, idx)
    assert np.allclose(p, f["rv_m_ma"].to_numpy()[idx])


def test_har_fits_and_predicts():
    f = _frame(80)
    m = HARModel().fit(f, np.arange(0, 60))
    assert m.coef_ is not None and m.coef_.shape == (4,)
    p = m.predict(f, np.arange(60, 80))
    assert p.shape == (20,) and np.all(np.isfinite(p))
