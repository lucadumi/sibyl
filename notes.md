# Sibyl — Working Notes

## Problem statement (equity volatility forecasting)
1. **Task:** Forecast forward 21-day realized volatility of a liquid equity ETF (SPY)
   using only information available at time *t* (strictly causal, no lookahead).
2. **Target:** forward 21-day realized volatility — the annualized standard deviation
   of daily log returns over the *next* 21 trading days (t+1 … t+21), i.e. next
   month's average vol (HAR-style). The label is future-looking by construction, so
   it is created only in the modeling/backtest code, never in feature construction.
3. **Features (all lagged/causal):** past log returns, past realized vol at several
   horizons, and calendar features (day-of-week, month).
4. **Evaluation:** expanding-window walk-forward backtest; per-fold scaling only.
   Metrics: RMSE, MAE, and directional accuracy vs naive (last value),
   moving-average, and a classical baseline (ARIMA or gradient-boosted tree).
5. **Success criterion:** the deep model must beat *every* baseline out-of-sample,
   reported as mean ± spread over multiple seeds — not a single lucky run.

## Decisions log
- 2026-07-28: Target chosen = **equity volatility (SPY)**, per README's quant focus.
- 2026-07-28: Forecast target = **forward 21-day realized volatility** (mean vol over
  the next month, HAR-style).

## Open questions
- Data source: `yfinance` daily bars to start; revisit intraday later if needed.
- Trailing realized-vol window for *features* still to be tuned; forecast horizon is
  fixed at 21 trading days.
