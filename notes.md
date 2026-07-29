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
   reported as mean and spread over multiple seeds, not a single lucky run.
   **Outcome: not met.** The LSTM and GRU clearly beat naive and moving-average but only
   match HAR, and the Transformer loses to it. Recorded rather than revised: the
   criterion was the right one, and moving it after seeing the results would defeat the
   purpose of setting it. Evidence in the results sections below (paired t = 0.59, seed
   spread comparable to the margin, bootstrap Sharpe interval straddling zero).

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
- 2026-07-28: Stronger model = a small **Transformer encoder** (2 layers, 4 heads,
  hidden 32, fixed sinusoidal positions, last-timestep readout). Attention is unmasked
  across the window, which is safe because the window is built causally: every timestep
  it can attend to is already at or before the prediction day.
- 2026-07-28: Ablations are **one factor at a time** around a fixed reference config
  (LSTM, lookback 20, all features, standardized target) across four axes: architecture,
  lookback, feature subset, and normalization. One knob at a time is what makes a
  result attributable; a full grid would say which corner won but not which choice
  earned it. Every config is re-fit per fold by the same harness, so nothing is
  flattered by a shortcut.
- 2026-07-28: The normalization axis doubles as a leakage guard. All three recipes
  (`standard`, `log`, `none`) fit their statistics on training rows only, so switching
  recipes changes the model, never the information set.
- 2026-07-29: Report a **paired fold-by-fold comparison**, not just a ranking of mean
  RMSE. Every model sees the same 53 folds, so the honest question is the win rate and
  the size of the average gap next to that gap's own variation. This is what showed the
  nets' edge over HAR is inside the noise (see results).
- 2026-07-29: Score forecasts as a **cost-aware volatility-targeting strategy**, not
  only by RMSE. Position = `target_vol / forecast`, capped, lagged one day, charged on
  turnover. Always report two null hypotheses: buy-and-hold (never rescale) and an
  oracle sized on realized future vol (the unattainable ceiling). Sharpe on one path is
  a single draw, so the gap against buy-and-hold gets a paired moving-block bootstrap
  (21-day blocks, matching the horizon) rather than a bare point estimate.
- 2026-07-29: Every strategy, including buy-and-hold, is charged for its initial entry,
  so no strategy gets into its position for free while the rebalancing ones pay.
- 2026-07-29: Runs are pinned to a **frozen data snapshot** (`data/raw/`, gitignored).
  Two things made repeat runs disagree in the fourth decimal:
  1. `auto_adjust=True` recomputes dividend and split adjustments on every download, so
     3188 of 4166 closes changed between two pulls taken a day apart.
  2. Querying during market hours returns an unsettled bar. A single NaN close is not
     harmless: trailing windows spanning it go NaN, and because the target is the
     trailing vol shifted back by the horizon, it silently deleted a usable row 21 days
     *earlier*. `download_prices` now drops incomplete bars at the source.
  Without this the headline table and the ablation table were not comparable, since
  they had been built from different downloads.

## Results (SPY 2010-2026, 53 folds)
All numbers below come from one frozen data snapshot (see the reproducibility note),
mean +/- std across folds (lower RMSE/MAE is better, higher dir-acc is better):

| model       | RMSE            | MAE             | dir. acc |
|-------------|-----------------|-----------------|----------|
| lstm        | 0.058 +/- 0.059 | 0.048 +/- 0.046 | 0.67     |
| gru         | 0.058 +/- 0.057 | 0.048 +/- 0.043 | 0.66     |
| har         | 0.059 +/- 0.054 | 0.048 +/- 0.040 | 0.65     |
| transformer | 0.060 +/- 0.058 | 0.050 +/- 0.045 | 0.67     |
| naive       | 0.067 +/- 0.067 | 0.056 +/- 0.061 | 0.00     |
| moving_avg  | 0.068 +/- 0.075 | 0.059 +/- 0.064 | 0.64     |

Naive dir-acc is 0 by construction (persistence predicts no change), a sanity check
on the directional metric.

### The headline ranking does not survive a paired test
Ranking by mean RMSE hides how noisy the gaps are. Since every model is scored on the
same 53 folds, the sharper question is how often a model wins on a given fold, and how
big its average edge is next to the fold-to-fold variation of that edge:

| model       | beats HAR | mean RMSE gain | gap std | t-stat |
|-------------|-----------|----------------|---------|--------|
| lstm        | 64%       | +0.00078       | 0.0096  | +0.59  |
| gru         | 60%       | +0.00077       | 0.0066  | +0.85  |
| transformer | 49%       | -0.00179       | 0.0101  | -1.29  |
| naive       | 23%       | -0.00813       | 0.0169  | -3.49  |
| moving_avg  | 47%       | -0.00958       | 0.0353  | -1.97  |

**The LSTM and GRU do not convincingly beat HAR.** They win about 60 to 64 percent of
folds, but the average gain (0.0008) is an order of magnitude smaller than the
fold-to-fold spread of that gain (0.0066 to 0.0096), giving t-statistics under 1. The
same test flags naive as clearly worse (t = -3.49), so it does have the power to
detect a real difference; it simply does not find one here. Seed noise points the same
way: re-running the reference LSTM under three seeds moves mean RMSE by roughly 0.0005,
comparable to the entire claimed margin over HAR.

**The Transformer loses to HAR** (0.0604 vs 0.0586, t = -1.29) despite matching the
LSTM on directional accuracy. Adding capacity did not help on ~3,300 training rows of
a noise-dominated, strongly mean-reverting series.

Honest read: the defensible claim is that the recurrent nets *match* HAR and clearly
beat naive and moving-average, not that they beat HAR. HAR is a very strong baseline
for realized volatility, and the fanciest model here is the worst of the three nets.
Reproduce with `python scripts/run_backtest.py --ticker SPY --start 2010-01-01 --deep`.

## Ablations (SPY 2010-2026, 53 folds, 3 seeds)
One knob varied at a time around a reference config (LSTM, lookback 20, all features,
standardized target). `seed std` is the spread of the fold-mean across seeds, and it is
the number that decides whether a gap is real. HAR scores 0.0586 on the same folds.

| axis          | setting      | RMSE   | seed std | dir. acc |
|---------------|--------------|--------|----------|----------|
| architecture  | lstm         | 0.0578 | 0.00045  | 0.667    |
| architecture  | gru          | 0.0584 | 0.00067  | 0.661    |
| architecture  | transformer  | 0.0600 | 0.00166  | 0.669    |
| lookback      | 60           | 0.0576 | 0.00051  | 0.668    |
| lookback      | 20           | 0.0578 | 0.00045  | 0.667    |
| lookback      | 10           | 0.0580 | 0.00045  | 0.665    |
| lookback      | 40           | 0.0581 | 0.00026  | 0.665    |
| lookback      | 5            | 0.0584 | 0.00078  | 0.665    |
| features      | all          | 0.0578 | 0.00045  | 0.667    |
| features      | no_quarterly | 0.0586 | 0.00052  | 0.662    |
| features      | no_smoothed  | 0.0586 | 0.00078  | 0.660    |
| features      | har          | 0.0589 | 0.00041  | 0.668    |
| features      | level_only   | 0.0602 | 0.00033  | 0.655    |
| normalization | standard     | 0.0578 | 0.00045  | 0.667    |
| normalization | log          | 0.0578 | 0.00022  | 0.690    |
| normalization | none         | 0.0589 | 0.00050  | 0.660    |

**Only the feature axis produces gaps clearly larger than seed noise.** Going from all
five columns to the current level alone costs 0.0024 RMSE, roughly five times the seed
spread, and the ordering is monotone: every column removed makes things worse. That is
the one solid conclusion here. Note `level_only` (0.0602) is worse than HAR, so the net
is not just relearning persistence, it is genuinely combining horizons.

**Normalization matters, but only as "do it at all".** Turning scaling off costs 0.0011.
Standardized and log targets are indistinguishable on RMSE (0.05782 vs 0.05784), though
the log target gives the best directional accuracy of any run (0.690 vs 0.667) and the
tightest seed spread, which fits the fact that vol is positive and right-skewed.

**The lookback axis is noise.** The spread across all five settings (0.0576 to 0.0584)
is about the size of the seed spread. A single-seed version of this same grid ranked
lookback 5 the second *best* setting; with three seeds it is the *worst*. That reversal
is the clearest argument in this project for never tuning on one seed.

**The Transformer is the least stable model, not just the weakest.** Its seed spread
(0.00166) is nearly four times the LSTM's, and its three runs came in at 0.0604, 0.0582
and 0.0615. One of those three would have beaten HAR. Reporting only the lucky seed
would have produced the opposite headline.

**Selection caveat.** These configurations are scored on the same walk-forward folds
used to report results, so the best cell is optimistically biased and the ablation is
exploratory analysis, not a clean model-selection procedure. An unbiased version needs
an inner selection loop that never touches the outer test folds. The honest use of this
table is direction ("features help, lookback does not"), not a leaderboard.

Reproduce with `python scripts/run_ablations.py --ticker SPY --start 2010-01-01 --seeds 3`
(about 45 minutes on CPU; `--quick` trims every axis for a fast sanity run).

## Cost-aware PnL (SPY 2013-2026, net of 1 bp)
RMSE says which forecast is closest. It does not say whether the difference is worth
anything. Each forecast is turned into a position by volatility targeting
(`position = 0.15 / forecast`, capped at 2x, lagged one day so a forecast made at t
earns t+1's return), and charged for turnover. Two null hypotheses are always shown:
`buy_and_hold` never rescales, and `oracle` sizes on the realized future vol, which no
one can know.

| strategy     | Sharpe | ann vol | vol target miss | max DD | ann turnover |
|--------------|--------|---------|-----------------|--------|--------------|
| oracle       | 2.14   | 0.152   | 0.002           | -12%   | 10.0         |
| har          | 0.96   | 0.154   | 0.004           | -21%   | 18.8         |
| lstm         | 0.95   | 0.160   | 0.010           | -26%   | 8.2          |
| gru          | 0.95   | 0.155   | 0.005           | -23%   | 9.8          |
| transformer  | 0.88   | 0.163   | 0.013           | -26%   | 14.3         |
| naive        | 0.88   | 0.164   | 0.014           | -20%   | 10.1         |
| buy_and_hold | 0.87   | 0.170   | 0.020           | -34%   | 0.1          |
| moving_avg   | 0.79   | 0.185   | 0.035           | -39%   | 2.1          |

**A perfect vol forecast would be worth a fortune, and ours capture almost none of it.**
The oracle lifts Sharpe from 0.87 to 2.14 and cuts max drawdown from -34% to -12%, so
volatility forecasting is genuinely valuable in principle. Every real model lands
between 0.79 and 0.96, capturing under 7 percent of the available gain. A paired
moving-block bootstrap of the Sharpe gap against buy-and-hold:

| strategy    | Sharpe gap | 95% interval    | beats buy-and-hold |
|-------------|------------|-----------------|--------------------|
| oracle      | +1.27      | [+0.97, +1.60]  | 100%               |
| har         | +0.09      | [-0.14, +0.32]  | 74%                |
| lstm        | +0.08      | [-0.09, +0.25]  | 78%                |
| gru         | +0.08      | [-0.12, +0.28]  | 74%                |
| transformer | +0.02      | [-0.20, +0.23]  | 54%                |
| naive       | +0.01      | [-0.29, +0.31]  | 50%                |
| moving_avg  | -0.08      | [-0.27, +0.11]  | 19%                |

Only the oracle's interval excludes zero. **No real forecast reliably beats simply
holding SPY**, which is the same verdict the paired RMSE test reached, now in units a
desk would care about.

### Costs change the ranking, and RMSE never saw it coming
HAR wins on Sharpe at zero cost but trades more than twice as much as the LSTM (18.8 vs
8.2 annual turnover), so it decays more than twice as fast:

| cost (bps)   | 0    | 2    | 5    | 10   | 20   |
|--------------|------|------|------|------|------|
| har          | 0.97 | 0.94 | 0.91 | 0.85 | 0.72 |
| lstm         | 0.96 | 0.95 | 0.93 | 0.90 | 0.85 |
| gru          | 0.96 | 0.94 | 0.92 | 0.89 | 0.83 |
| buy_and_hold | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 |

Crossings solved on a fine cost grid: HAR and the LSTM swap places at **1.9 bps**, HAR
stops beating buy-and-hold at **8.3 bps**, and the LSTM keeps beating it until
**17.5 bps** (GRU 14.2 bps). **The LSTM's real advantage is not accuracy, it is
smoothness**: its forecasts move less, so it trades less, so it tolerates roughly double
the trading cost. RMSE and directional accuracy are both blind to this, which is the
argument for scoring a forecast the way it would actually be used.

Caveats: financing is charged at zero by default while average leverage is about 1.15,
which mildly flatters every targeted strategy relative to buy-and-hold (pass
`--financing-bps` to charge it). The oracle uses information from the future by
construction and is a ceiling, not a strategy.

Reproduce with `python scripts/run_backtest.py --deep` then `python scripts/run_pnl.py`.

## Open questions
- Data source: `yfinance` daily bars to start; revisit intraday later if needed.
- Trailing realized-vol window for *features* still to be tuned; forecast horizon is
  fixed at 21 trading days.
