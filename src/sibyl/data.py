"""Data loading and causal target construction for Sibyl.

Everything in this module is strictly *causal*: a value at timestamp ``t`` is
computed only from information available up to and including ``t``. Realized
volatility here is a **trailing** rolling statistic. Turning it into a
forecasting target (shifting it one step into the future) is the modeling code's
job — never done here — so that feature construction can never leak the future.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_TICKER = "SPY"
TRADING_DAYS = 252


def download_prices(
    ticker: str = DEFAULT_TICKER,
    start: str = "2010-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Download daily OHLCV bars as a lower-cased, single-index DataFrame.

    yfinance returns MultiIndex columns ``(field, ticker)`` even for a single
    ticker; we flatten to just the field level so downstream code sees plain
    ``close`` / ``high`` / ``low`` / ``open`` / ``volume`` columns.
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker!r} ({start}..{end})")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df.index.name = "date"
    return df


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns: ln(close_t) - ln(close_{t-1})."""
    return np.log(close.astype(float)).diff()


def realized_vol(returns: pd.Series, window: int = 21, annualize: bool = True) -> pd.Series:
    """Trailing realized volatility = rolling std of returns over ``window`` days.

    This is a backward-looking window, so it is safe to use as a feature at time
    ``t``. Annualization scales daily vol by sqrt(252).
    """
    vol = returns.rolling(window).std()
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS)
    return vol


def build_dataset(
    ticker: str = DEFAULT_TICKER,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    vol_window: int = 21,
) -> pd.DataFrame:
    """Return a tidy, causal frame: ``close``, ``log_return``, ``realized_vol``.

    Rows before the rolling windows have warmed up will contain NaNs; callers
    decide how to drop or impute them (dropping is the safe default).
    """
    px = download_prices(ticker, start=start, end=end)
    close = px["close"]
    ret = log_returns(close)
    rv = realized_vol(ret, window=vol_window)
    return pd.DataFrame({"close": close, "log_return": ret, "realized_vol": rv})
