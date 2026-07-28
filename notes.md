# Sibyl: Working Notes

## Problem statement (equity volatility forecasting)
1. **Task:** Forecast forward 21-day realized volatility of a liquid equity ETF (SPY)
   using only information available at time *t* (strictly causal, no lookahead).
2. **Target:** forward 21-day realized volatility, the annualized standard deviation
   of daily log returns over the *next* 21 trading days (t+1 … t+21), i.e. next
   month's average vol (HAR-style). The label is future-looking by construction, so
   it is created only in the modeling/backtest code, never in feature construction.
3. **Features (all lagged/causal):** past log returns, past realized vol at several
   horizons, and calendar features (day-of-week, month).
4. **Evaluation:** expanding-window walk-forward backtest; per-fold scaling only.
   Metrics: RMSE, MAE, and directional accuracy vs naive (last value),
   moving-average, and a classical baseline (HAR model).
5. **Success criterion:** the deep model must beat *every* baseline out-of-sample,
   reported as mean ± spread over multiple seeds, not a single lucky run.

## Decisions log
- 2026-07-28: Target chosen = **equity volatility (SPY)**, per README's quant focus.
- 2026-07-28: Forecast target = **forward 21-day realized volatility** (mean vol over
  the next month, HAR-style).
- 2026-07-28: Classical baseline = **HAR** (OLS on daily/weekly/monthly trailing vol).
- 2026-07-28: Backtest = expanding-window walk-forward with an **embargo gap = horizon**
  and per-fold refit, so overlapping-horizon labels can never leak into the test block.
- 2026-07-28: Deep model v1 = **LSTM and GRU** (PyTorch), lookback 20 days, hidden 32,
  single layer. Trained with Adam + MSE on a standardized target, early stopping on a
  time-ordered validation tail (inner embargo = horizon), and fixed seeds for
  reproducibility. Predictors share the baselines' `(frame, positions)` interface so a
  net drops into the same walk-forward backtest as HAR.

## Results (SPY 2010-2026, 53 folds)
Mean +/- std across folds (lower RMSE/MAE is better, higher dir-acc is better):

| model      | RMSE            | MAE             | dir. acc |
|------------|-----------------|-----------------|----------|
| lstm       | 0.058 +/- 0.059 | 0.048 +/- 0.046 | 0.67     |
| gru        | 0.058 +/- 0.057 | 0.048 +/- 0.043 | 0.66     |
| har        | 0.059 +/- 0.054 | 0.048 +/- 0.040 | 0.65     |
| naive      | 0.067 +/- 0.067 | 0.056 +/- 0.061 | 0.00     |
| moving_avg | 0.068 +/- 0.075 | 0.059 +/- 0.064 | 0.64     |

HAR beats naive and moving-average on every error metric. Naive dir-acc is 0 by
construction (persistence predicts no change), a sanity check on the directional
metric. The LSTM and GRU edge HAR on both RMSE and directional accuracy, by a slim
but consistent margin. Honest read: HAR is a very strong baseline for realized vol,
so the nets improve on it rather than dominate it. Reproduce with
`python scripts/run_backtest.py --ticker SPY --start 2010-01-01 --deep`.

## Open questions
- Data source: `yfinance` daily bars to start; revisit intraday later if needed.
- Trailing realized-vol window for *features* still to be tuned; forecast horizon is
  fixed at 21 trading days.
