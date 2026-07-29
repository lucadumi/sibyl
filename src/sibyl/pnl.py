"""Turn a volatility forecast into a position and charge it for trading.

RMSE says which forecast is closest. It does not say whether the difference is
worth anything, and a forecast that wins on RMSE can still lose money once
trading costs are charged. This module closes that gap with the standard
industrial use of a volatility forecast: **volatility targeting**, where the
position is scaled so the portfolio aims at a constant risk level.

    position_t = target_vol / forecast_t   (capped, never negative)

A better forecast should hold realized risk closer to the target and do it with
less trading. The direction of the market is never forecast here, so this is an
evaluation of the *risk* model, not a market-timing strategy.

Two guards keep the result honest:

* **The position is lagged.** A forecast made at the close of day t sizes the
  position that earns day t+1's return. Costs are charged when the position
  moves, not when the return arrives.
* **Two null hypotheses are always reported.** ``buy_and_hold`` (never rescale)
  shows whether vol targeting helps at all, and ``oracle`` (size on the realized
  future vol, which no one can know) shows the ceiling a perfect forecast would
  reach. A model that cannot beat buy-and-hold, or an oracle that barely beats
  it, means the forecasting differences are economically irrelevant.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from sibyl.data import TRADING_DAYS

# Round-trip cost per unit of turnover. SPY is about as liquid as equities get,
# so 1 bp is a fair default; the CLI sweeps a range because the honest question
# is at what cost level any edge disappears.
DEFAULT_COST_BPS = 1.0


def simple_returns(close: pd.Series) -> pd.Series:
    """Arithmetic returns, which are what a levered position actually earns."""
    return close.astype(float).pct_change()


def vol_target_position(
    forecast: pd.Series, target_vol: float = 0.15, max_leverage: float = 2.0
) -> pd.Series:
    """Scale exposure so predicted risk equals ``target_vol``.

    Forecasts are annualized volatilities, so the ratio is unitless. The cap
    stops a near-zero forecast from demanding absurd leverage, which is a real
    risk control and not a fitting choice.
    """
    forecast = forecast.astype(float)
    position = target_vol / forecast.replace(0.0, np.nan)
    return position.clip(lower=0.0, upper=max_leverage)


def strategy_returns(
    position: pd.Series,
    asset_return: pd.Series,
    cost_bps: float = DEFAULT_COST_BPS,
    financing_bps: float = 0.0,
) -> pd.DataFrame:
    """Apply a position to returns, charging costs on turnover.

    ``position`` is what we hold *after* trading at the close of each day, so it
    is lagged one day before meeting a return: the forecast at t earns t+1. The
    cost of moving into that position is charged over the same period, so no
    trade is free and none is charged before it happens.
    """
    position = position.astype(float)
    asset_return = asset_return.astype(float).reindex(position.index)

    held = position.shift(1)  # what we actually owned when the return landed
    # Before the first day we hold nothing, so entering the book is itself a
    # trade. Charging it keeps buy-and-hold from getting a free entry that the
    # rebalancing strategies have to pay for.
    previously_held = position.shift(2).fillna(0.0)
    traded = held.sub(previously_held).abs()

    gross = held * asset_return
    cost = (cost_bps / 10_000.0) * traded
    # Borrowed exposure has to be funded; lending the unused cash earns the same
    # rate. Zero by default, which quietly flatters any levered strategy.
    financing = (financing_bps / 10_000.0 / TRADING_DAYS) * (held - 1.0)

    out = pd.DataFrame(
        {"gross": gross, "cost": cost, "financing": financing, "traded": traded}
    )
    out["net"] = out["gross"] - out["cost"] - out["financing"]
    return out.dropna()


def max_drawdown(net: pd.Series) -> float:
    """Worst peak-to-trough fall of the compounded equity curve."""
    if net.empty:
        return float("nan")
    equity = (1.0 + net).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def performance(
    parts: pd.DataFrame, position: pd.Series, target_vol: Optional[float] = None
) -> Dict[str, float]:
    """Summarize one strategy: risk-adjusted return, cost drag, and risk control."""
    net, gross = parts["net"], parts["gross"]
    if net.empty:
        return {}
    ann_vol = float(net.std() * np.sqrt(TRADING_DAYS))
    ann_return = float(net.mean() * TRADING_DAYS)
    gross_vol = float(gross.std() * np.sqrt(TRADING_DAYS))
    held = position.shift(1).reindex(net.index)

    out = {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": ann_return / ann_vol if ann_vol > 0 else float("nan"),
        "gross_sharpe": (
            float(gross.mean() * TRADING_DAYS) / gross_vol if gross_vol > 0 else float("nan")
        ),
        "max_drawdown": max_drawdown(net),
        "ann_turnover": float(parts["traded"].mean() * TRADING_DAYS),
        "cost_drag": float(parts["cost"].mean() * TRADING_DAYS),
        "avg_leverage": float(held.mean()),
    }
    if target_vol is not None:
        # The point of vol targeting is hitting the target, so miss it is a
        # first-class score, not an afterthought.
        out["vol_target_miss"] = abs(ann_vol - target_vol)
    return out


def evaluate(
    predictions: pd.DataFrame,
    asset_return: pd.Series,
    target_vol: float = 0.15,
    cost_bps: float = DEFAULT_COST_BPS,
    max_leverage: float = 2.0,
    financing_bps: float = 0.0,
) -> pd.DataFrame:
    """Score every forecast column, plus buy-and-hold and a perfect-foresight oracle.

    ``predictions`` is the walk-forward output: one column per model, an
    ``actual`` column holding the realized forward vol, indexed by date. Every
    forecast in it is already out-of-sample.
    """
    rows = []
    models = [c for c in predictions.columns if c != "actual"]

    for name in models:
        pos = vol_target_position(predictions[name], target_vol, max_leverage)
        parts = strategy_returns(pos, asset_return, cost_bps, financing_bps)
        rows.append({"strategy": name, **performance(parts, pos, target_vol)})

    hold = pd.Series(1.0, index=predictions.index)
    parts = strategy_returns(hold, asset_return, cost_bps, financing_bps)
    rows.append({"strategy": "buy_and_hold", **performance(parts, hold, target_vol)})

    if "actual" in predictions.columns:
        pos = vol_target_position(predictions["actual"], target_vol, max_leverage)
        parts = strategy_returns(pos, asset_return, cost_bps, financing_bps)
        rows.append({"strategy": "oracle", **performance(parts, pos, target_vol)})

    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)


def cost_sensitivity(
    predictions: pd.DataFrame,
    asset_return: pd.Series,
    cost_grid=(0.0, 1.0, 5.0, 10.0, 20.0),
    target_vol: float = 0.15,
    max_leverage: float = 2.0,
    financing_bps: float = 0.0,
) -> pd.DataFrame:
    """Net Sharpe of every strategy across a range of trading costs.

    Any edge that only exists at zero cost is not an edge. This shows where each
    strategy breaks even against buy-and-hold.
    """
    frames = []
    for bps in cost_grid:
        table = evaluate(
            predictions, asset_return, target_vol, bps, max_leverage, financing_bps
        )[["strategy", "sharpe"]]
        frames.append(table.assign(cost_bps=bps))
    long = pd.concat(frames, ignore_index=True)
    return long.pivot(index="strategy", columns="cost_bps", values="sharpe")


def sharpe(net: pd.Series) -> float:
    """Annualized Sharpe of a daily return series."""
    sd = float(net.std())
    if sd == 0 or not np.isfinite(sd):
        return float("nan")
    return float(net.mean() / sd * np.sqrt(TRADING_DAYS))


def bootstrap_sharpe_diff(
    net: pd.Series,
    benchmark: pd.Series,
    n_boot: int = 2000,
    block: int = 21,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired moving-block bootstrap of the Sharpe gap against a benchmark.

    A Sharpe computed on one 13-year path is a single draw, so quoting it
    without a spread repeats the mistake the RMSE analysis was careful to avoid.
    Blocks of ``block`` days are resampled (daily returns are not independent,
    and the forecast horizon is 21 days), and the *same* blocks are drawn from
    both series so the comparison keeps their co-movement.

    Returns the observed gap, a 95 percent interval, and how often the strategy
    wins across resamples.
    """
    paired = pd.concat([net.rename("a"), benchmark.rename("b")], axis=1).dropna()
    n = len(paired)
    if n < block * 2:
        return {}
    a, b = paired["a"].to_numpy(), paired["b"].to_numpy()
    rng = np.random.RandomState(seed)
    n_blocks = int(np.ceil(n / block))
    starts_pool = n - block + 1

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.randint(0, starts_pool, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        sa, sb = a[idx], b[idx]
        da = sa.mean() / sa.std() if sa.std() > 0 else np.nan
        db = sb.mean() / sb.std() if sb.std() > 0 else np.nan
        diffs[i] = (da - db) * np.sqrt(TRADING_DAYS)

    diffs = diffs[np.isfinite(diffs)]
    observed = sharpe(paired["a"]) - sharpe(paired["b"])
    return {
        "sharpe_diff": observed,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "prob_beats": float((diffs > 0).mean()),
    }


def significance_vs_buy_and_hold(
    predictions: pd.DataFrame,
    asset_return: pd.Series,
    target_vol: float = 0.15,
    cost_bps: float = DEFAULT_COST_BPS,
    max_leverage: float = 2.0,
    financing_bps: float = 0.0,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap every strategy's Sharpe gap against simply holding the asset."""
    hold = pd.Series(1.0, index=predictions.index)
    bench = strategy_returns(hold, asset_return, cost_bps, financing_bps)["net"]

    rows = []
    for name in predictions.columns:
        label = "oracle" if name == "actual" else name
        pos = vol_target_position(predictions[name], target_vol, max_leverage)
        net = strategy_returns(pos, asset_return, cost_bps, financing_bps)["net"]
        stats = bootstrap_sharpe_diff(net, bench, n_boot=n_boot, seed=seed)
        if stats:
            rows.append({"strategy": label, **stats})
    return pd.DataFrame(rows).sort_values("sharpe_diff", ascending=False).reset_index(drop=True)
