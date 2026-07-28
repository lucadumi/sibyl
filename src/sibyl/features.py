"""Turn raw prices into a causal supervised frame for volatility forecasting.

The label is *forward* 21-day realized volatility (annualized std of daily log
returns over t+1 .. t+horizon). It is built here, in the modeling layer, by
shifting a trailing statistic into the past; feature construction in
``sibyl.data`` never does this, so features stay strictly causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sibyl.data import TRADING_DAYS, realized_vol

# Columns a model is allowed to see at time t (all backward-looking).
FEATURE_COLS = ["rv_d", "rv_w", "rv_m", "rv_q", "rv_m_ma"]


def make_supervised(df: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Build features + forward-vol target from a frame with ``log_return``.

    Returns a NaN-free frame with the HAR-style volatility features, a
    ``current_level`` column (trailing ``horizon``-day vol, used as the naive
    forecast and the direction reference), and the ``target``.
    """
    if "log_return" not in df.columns:
        raise KeyError("expected a 'log_return' column (see sibyl.data.build_dataset)")
    ret = df["log_return"]

    rv_d = np.sqrt(TRADING_DAYS) * ret.abs()          # 1-day vol proxy (daily)
    rv_w = realized_vol(ret, 5)                        # weekly
    rv_m = realized_vol(ret, horizon)                 # monthly (current level)
    rv_q = realized_vol(ret, 63)                      # quarterly
    rv_m_ma = rv_m.rolling(63).mean()                 # smoothed level (for MA baseline)

    # Forward realized vol: trailing horizon-day vol observed horizon days ahead.
    target = realized_vol(ret, horizon).shift(-horizon)

    out = pd.DataFrame(
        {
            "rv_d": rv_d,
            "rv_w": rv_w,
            "rv_m": rv_m,
            "rv_q": rv_q,
            "rv_m_ma": rv_m_ma,
            "current_level": rv_m,
            "target": target,
        }
    )
    return out.dropna()
