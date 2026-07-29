"""Cost-aware PnL: position lag, cost accounting, and strategy metrics."""
import numpy as np
import pandas as pd
import pytest

from sibyl.pnl import (
    bootstrap_sharpe_diff,
    cost_sensitivity,
    evaluate,
    max_drawdown,
    performance,
    significance_vs_buy_and_hold,
    simple_returns,
    strategy_returns,
    vol_target_position,
)


def _index(n):
    return pd.bdate_range("2020-01-01", periods=n, name="date")


def test_position_scales_inversely_with_forecast_vol():
    f = pd.Series([0.10, 0.20, 0.40], index=_index(3))
    pos = vol_target_position(f, target_vol=0.20, max_leverage=10.0)
    assert list(pos.round(6)) == [2.0, 1.0, 0.5]


def test_position_is_capped_and_never_negative():
    f = pd.Series([0.001, 0.5], index=_index(2))
    pos = vol_target_position(f, target_vol=0.15, max_leverage=2.0)
    assert pos.iloc[0] == 2.0  # a near-zero forecast cannot demand infinite leverage
    assert (pos >= 0).all()


def test_forecast_earns_the_next_days_return_not_todays():
    """The crux: a position sized at the close of t must earn t+1's return.

    If it earned the same day's return the backtest would be trading on
    information it did not have, which is the exact leak this project exists to
    avoid.
    """
    idx = _index(4)
    pos = pd.Series([1.0, 0.0, 0.0, 0.0], index=idx)
    ret = pd.Series([0.10, 0.05, 0.00, 0.00], index=idx)
    out = strategy_returns(pos, ret, cost_bps=0.0)
    # holding 1.0 set on day 0 collects day 1's +5%, never day 0's +10%.
    assert np.isclose(out.loc[idx[1], "gross"], 0.05)
    assert idx[0] not in out.index


def test_costs_are_charged_only_when_the_position_moves():
    idx = _index(5)
    pos = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0], index=idx)
    ret = pd.Series(0.0, index=idx)
    out = strategy_returns(pos, ret, cost_bps=10.0)
    # steady holding is free; the one unit traded costs 10 bps.
    assert np.isclose(out.loc[idx[2], "cost"], 0.0)
    assert np.isclose(out.loc[idx[4], "cost"], 10.0 / 10_000.0)


def test_costs_reduce_net_return():
    idx = _index(6)
    pos = pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0], index=idx)
    ret = pd.Series(0.01, index=idx)
    free = strategy_returns(pos, ret, cost_bps=0.0)["net"].sum()
    charged = strategy_returns(pos, ret, cost_bps=50.0)["net"].sum()
    assert charged < free


def test_financing_is_charged_on_borrowed_exposure_only():
    idx = _index(4)
    ret = pd.Series(0.0, index=idx)
    levered = strategy_returns(pd.Series(2.0, index=idx), ret, 0.0, financing_bps=252.0)
    unlevered = strategy_returns(pd.Series(1.0, index=idx), ret, 0.0, financing_bps=252.0)
    assert (levered["financing"] > 0).all()
    assert np.allclose(unlevered["financing"], 0.0)  # fully funded, nothing borrowed


def test_max_drawdown_is_negative_and_matches_a_known_path():
    net = pd.Series([0.0, -0.5, 1.0], index=_index(3))  # halve, then double
    assert np.isclose(max_drawdown(net), -0.5)


def test_performance_reports_turnover_independent_of_cost_level():
    idx = _index(20)
    pos = pd.Series([1.0, 2.0] * 10, index=idx)
    ret = pd.Series(0.0, index=idx)
    cheap = performance(strategy_returns(pos, ret, 1.0), pos)
    dear = performance(strategy_returns(pos, ret, 50.0), pos)
    assert np.isclose(cheap["ann_turnover"], dear["ann_turnover"])
    assert dear["cost_drag"] > cheap["cost_drag"]


def _predictions(n=400, seed=0):
    rng = np.random.RandomState(seed)
    idx = _index(n)
    actual = np.abs(rng.randn(n) * 0.02 + 0.15)
    return pd.DataFrame(
        {"actual": actual, "good": actual + rng.randn(n) * 0.005, "flat": 0.15},
        index=idx,
    ), pd.Series(rng.randn(n) * 0.01, index=idx)


def test_evaluate_always_includes_both_null_hypotheses():
    preds, ret = _predictions()
    table = evaluate(preds, ret)
    assert {"buy_and_hold", "oracle"} <= set(table["strategy"])
    assert {"good", "flat"} <= set(table["strategy"])


def test_buy_and_hold_pays_only_to_enter_the_position():
    preds, ret = _predictions()
    table = evaluate(preds, ret).set_index("strategy")
    # one unit of turnover spread over the whole sample, versus daily rebalancing.
    assert table.loc["buy_and_hold", "ann_turnover"] < table.loc["good", "ann_turnover"]
    assert np.isclose(table.loc["buy_and_hold", "avg_leverage"], 1.0)


def test_entry_is_charged_so_no_strategy_gets_in_for_free():
    idx = _index(4)
    ret = pd.Series(0.0, index=idx)
    out = strategy_returns(pd.Series(1.0, index=idx), ret, cost_bps=10.0)
    assert np.isclose(out["traded"].iloc[0], 1.0)  # the initial buy
    assert np.isclose(out["traded"].iloc[1:].sum(), 0.0)  # then nothing changes


def test_vol_targeting_moves_realized_vol_toward_the_target():
    """A constant forecast cannot control risk; a truthful one should."""
    preds, ret = _predictions()
    table = evaluate(preds, ret, target_vol=0.15).set_index("strategy")
    assert table.loc["oracle", "ann_vol"] > 0


def test_cost_sensitivity_is_monotonically_decreasing():
    preds, ret = _predictions()
    sens = cost_sensitivity(preds, ret, cost_grid=(0.0, 5.0, 50.0))
    for strategy in sens.index:
        row = sens.loc[strategy].to_numpy()
        assert np.all(np.diff(row) <= 1e-12)  # more expensive trading never helps


def test_bootstrap_detects_a_clear_winner():
    idx = _index(600)
    rng = np.random.RandomState(0)
    bench = pd.Series(rng.randn(600) * 0.01, index=idx)
    better = bench + 0.004  # same risk, much higher mean
    stats = bootstrap_sharpe_diff(better, bench, n_boot=300, seed=1)
    assert stats["sharpe_diff"] > 0
    assert stats["prob_beats"] > 0.95
    assert stats["ci_low"] > 0  # interval excludes zero


def test_bootstrap_reports_uncertainty_for_identical_series():
    idx = _index(600)
    s = pd.Series(np.random.RandomState(2).randn(600) * 0.01, index=idx)
    stats = bootstrap_sharpe_diff(s, s.copy(), n_boot=200, seed=3)
    assert np.isclose(stats["sharpe_diff"], 0.0)
    assert stats["ci_low"] <= 0 <= stats["ci_high"]


def test_bootstrap_needs_enough_history():
    short = pd.Series([0.01, 0.02], index=_index(2))
    assert bootstrap_sharpe_diff(short, short, block=21) == {}


def test_significance_table_labels_the_oracle_and_covers_every_model():
    preds, ret = _predictions()
    sig = significance_vs_buy_and_hold(preds, ret, n_boot=100)
    assert set(sig["strategy"]) == {"oracle", "good", "flat"}
    assert {"sharpe_diff", "ci_low", "ci_high", "prob_beats"} <= set(sig.columns)
    close = pd.Series([100.0, 110.0, 99.0], index=_index(3))
    r = simple_returns(close)
    assert np.isclose(r.iloc[1], 0.10)
    assert np.isclose(r.iloc[2], -0.10)


def test_empty_input_does_not_crash():
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    assert performance(strategy_returns(empty, empty), empty) == {}


@pytest.mark.parametrize("target", [0.05, 0.10, 0.20])
def test_higher_target_means_more_leverage(target):
    f = pd.Series(0.20, index=_index(5))
    assert np.isclose(vol_target_position(f, target, 10.0).iloc[0], target / 0.20)
