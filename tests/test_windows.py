"""Sequence windowing and leak-free scaling."""
import numpy as np

from sibyl.windows import Scaler, make_windows, time_split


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
