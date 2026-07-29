"""Sequence windowing and leak-free scaling."""
import numpy as np
import pandas as pd
import pytest

from sibyl.windows import Normalizer, Scaler, feature_matrix, make_windows, time_split


def test_make_windows_shape_and_causality():
    scaled = np.arange(100 * 3).reshape(100, 3).astype(float)
    seqs, kept = make_windows(scaled, np.array([5, 10, 50]), lookback=4)
    assert seqs.shape == (3, 4, 3)
    assert list(kept) == [5, 10, 50]
    for s, p in zip(seqs, kept):
        # window ends at p (inclusive) and reaches back exactly lookback-1 rows.
        assert np.allclose(s[-1], scaled[p])
        assert np.allclose(s[0], scaled[p - 3])


def test_make_windows_drops_short_history():
    scaled = np.zeros((10, 2))
    _, kept = make_windows(scaled, np.array([0, 1, 2, 5]), lookback=3)
    assert list(kept) == [2, 5]  # positions 0 and 1 lack 3 rows of history


def test_scaler_fit_on_train_subset_only():
    values = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 100])
    sc = Scaler.fit(values[:10])  # "train" block is all zeros
    assert np.allclose(sc.mean, 0.0)
    # an unseen block is scaled with train stats, not its own.
    assert np.allclose(sc.transform(values[10:]), 100.0 / sc.std)


def test_scaler_inverse_roundtrip():
    v = np.random.RandomState(0).randn(20, 3) * 5 + 2
    sc = Scaler.fit(v)
    assert np.allclose(sc.inverse(sc.transform(v)), v)


def test_time_split_embargo_gap():
    core, val = time_split(np.arange(100), val_frac=0.2, embargo=21)
    assert list(val) == list(range(80, 100))
    assert len(core) == 100 - 20 - 21
    assert core[-1] == 58  # last core position sits before the 21-row gap


def test_feature_matrix_selects_and_orders_columns():
    f = pd.DataFrame(
        {c: np.arange(5) * i for i, c in enumerate(["rv_d", "rv_w", "rv_m", "rv_q", "rv_m_ma"], 1)}
    )
    assert feature_matrix(f).shape == (5, 5)
    subset = feature_matrix(f, ["rv_m", "rv_d"])
    assert subset.shape == (5, 2)
    assert np.allclose(subset[:, 0], f["rv_m"])  # requested order is respected


@pytest.mark.parametrize("kind", ["standard", "log", "none"])
def test_normalizer_roundtrips_target(kind):
    X = np.random.RandomState(0).rand(50, 3) + 0.1
    y = np.random.RandomState(1).rand(50) * 0.3 + 0.05
    nz = Normalizer.fit(X, y, kind=kind)
    assert np.allclose(nz.inverse_y(nz.transform_y(y)), y)


def test_normalizer_fits_on_train_rows_only():
    X = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 100])
    y = np.concatenate([np.full(10, 0.1), np.full(10, 5.0)])
    nz = Normalizer.fit(X[:10], y[:10], kind="standard")
    assert np.allclose(nz.x_scaler.mean, 0.0)  # unseen block never moved the stats
    assert np.allclose(nz.y_scaler.mean, 0.1)


def test_normalizer_none_is_a_passthrough():
    X = np.random.RandomState(0).randn(10, 2)
    y = np.random.RandomState(1).rand(10) + 0.1
    nz = Normalizer.fit(X, y, kind="none")
    assert np.allclose(nz.transform_x(X), X)
    assert np.allclose(nz.transform_y(y), y)


def test_normalizer_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Normalizer.fit(np.zeros((5, 2)), np.ones(5), kind="minmax")
