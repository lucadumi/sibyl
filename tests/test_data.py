"""Data layer: incomplete bars are excluded and snapshots are reproducible."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from sibyl.data import build_dataset, cached_dataset, download_prices, realized_vol


def _fake_yfinance(frame, calls):
    """Stand in for the yfinance module so tests never touch the network."""
    module = types.ModuleType("yfinance")

    def download(ticker, start=None, end=None, auto_adjust=True, progress=False):
        calls.append(ticker)
        return frame.copy()

    module.download = download
    return module


@pytest.fixture
def prices(monkeypatch):
    idx = pd.bdate_range("2020-01-01", periods=300, name="date")
    frame = pd.DataFrame({"Close": np.linspace(100.0, 130.0, len(idx))}, index=idx)
    frame.loc[idx[-1], "Close"] = np.nan  # today's bar has not settled yet
    calls = []
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(frame, calls))
    return frame, idx, calls


def test_unsettled_bar_is_dropped(prices):
    _, idx, _ = prices
    out = download_prices("SPY")
    assert idx[-1] not in out.index
    assert out["close"].notna().all()


def test_unsettled_bar_would_otherwise_poison_earlier_rows(prices):
    """A single trailing NaN is not harmless: it deletes a usable row `horizon` back.

    The target is the trailing vol shifted back by the horizon, so a NaN at the
    end propagates backwards. Dropping the bar at the source is what keeps the
    last genuinely usable row.
    """
    _, idx, _ = prices
    ret = pd.Series(np.random.RandomState(0).randn(len(idx)) * 0.01, index=idx)
    ret.iloc[-1] = np.nan  # what an unsettled bar leaves behind
    poisoned = realized_vol(ret, 21).shift(-21)
    assert np.isnan(poisoned.iloc[-22])  # a row 21 days earlier is collateral damage


def test_build_dataset_has_no_missing_closes(prices):
    frame = build_dataset("SPY")
    assert frame["close"].notna().all()


def test_cache_is_written_then_reused(tmp_path, prices):
    _, _, calls = prices
    first = cached_dataset("SPY", cache_dir=tmp_path)
    assert len(calls) == 1
    second = cached_dataset("SPY", cache_dir=tmp_path)
    assert len(calls) == 1  # served from disk, no second download
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_cache_roundtrip_preserves_values(tmp_path, prices):
    """The snapshot on disk must equal what a fresh build produced, bit for bit.

    A lossy round-trip would quietly make cached and uncached runs disagree,
    which is exactly the drift the cache exists to prevent.
    """
    fresh = build_dataset("SPY")
    cached = cached_dataset("SPY", cache_dir=tmp_path)
    assert list(fresh.index) == list(cached.index)
    for col in fresh.columns:
        a, b = fresh[col].to_numpy(), cached[col].to_numpy()
        assert np.array_equal(a, b, equal_nan=True)


def test_cache_key_separates_different_requests(tmp_path, prices):
    _, _, calls = prices
    cached_dataset("SPY", cache_dir=tmp_path, vol_window=21)
    cached_dataset("SPY", cache_dir=tmp_path, vol_window=63)
    assert len(calls) == 2  # a different request must not reuse the wrong snapshot


def test_no_cache_dir_means_always_fresh(prices):
    _, _, calls = prices
    cached_dataset("SPY", cache_dir=None)
    cached_dataset("SPY", cache_dir=None)
    assert len(calls) == 2
