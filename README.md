# Sibyl: an honest walk-forward backtest for volatility forecasting

> **Sibyl**: named for the ancient prophetesses. The value here is not the prediction.
> It is the harness that refuses to fool itself about the prediction.

Forecasting forward 21-day realized volatility of SPY with LSTM, GRU and Transformer
models, evaluated by a leak-free expanding-window backtest against strong baselines, and
scored the way a desk would actually use it: net of trading costs.

## The headline result

**The deep models do not beat a linear baseline from 2009.**

Ranked by mean RMSE the LSTM looks like the winner. It is not, and three independent
checks say so:

| check | result |
|---|---|
| Paired test over 53 folds vs HAR | +0.0008 RMSE, **t = 0.59** (not significant) |
| Spread across 3 seeds | 0.0005, comparable to the entire claimed margin |
| Bootstrapped Sharpe gap vs buy-and-hold | +0.08, 95% CI **[-0.09, +0.25]** |

The same tests flag naive persistence as clearly worse (t = -3.49), so they do have the
power to detect a real difference. They simply do not find one between the neural nets
and HAR.

This is the project working as intended. A harness that only ever confirms your model is
not a harness.

## The task

Predict the annualized standard deviation of SPY daily log returns over the **next 21
trading days**, using only information available today.

- **Target:** `realized_vol(returns, 21).shift(-21)`, built only in the modeling layer so
  feature construction can never see the future.
- **Features:** trailing realized vol at 1, 5, 21 and 63 days, plus a smoothed level. All
  strictly backward-looking.
- **Data:** SPY daily bars, 2010 to 2026, 4,061 usable rows.
- **Evaluation:** expanding-window walk-forward, 53 folds, 2013-05 to 2026-06.

![SPY price, returns and realized volatility](results/plots/spy_overview.png)

The bottom panel is why the task is tractable at all: volatility clusters. Calm follows
calm and turmoil follows turmoil, which is exactly what makes persistence such a hard
baseline to beat and why HAR, a linear model on three trailing averages, is so strong.

## Forecast accuracy

![Walk-forward predictions](results/plots/spy_backtest.png)

Mean and std across 53 folds:

| model | RMSE | MAE | dir. acc | vs HAR: win rate | t-stat |
|---|---|---|---|---|---|
| lstm | 0.0578 (0.0594) | 0.0482 | 0.668 | 64% | +0.59 |
| gru | 0.0578 (0.0567) | 0.0477 | 0.662 | 60% | +0.85 |
| **har** | **0.0586 (0.0536)** | 0.0481 | 0.654 | reference | reference |
| transformer | 0.0604 (0.0581) | 0.0500 | 0.667 | 49% | -1.29 |
| naive | 0.0667 (0.0671) | 0.0561 | 0.000 | 23% | -3.49 |
| moving_avg | 0.0682 (0.0749) | 0.0587 | 0.642 | 47% | -1.97 |

Naive directional accuracy is 0 by construction (persistence predicts no change), which
is a sanity check on the metric rather than a result.

Note the ordering: **the fanciest model is the worst of the three nets.** The Transformer
loses to HAR outright on roughly 3,300 training rows.

## Ablations

![Ablations](results/plots/spy_ablations.png)

Four axes, one knob at a time, three seeds each. The error bars are seed spread, and they
are the reason most of this table says "no".

- **Only the feature axis clears the noise.** Cutting from five columns to the current
  level alone costs 0.0024 RMSE, about five times the seed spread, and the degradation is
  monotone. The level-only model is worse than HAR, so the net genuinely combines
  horizons rather than relearning persistence.
- **Lookback is noise.** All five settings span 0.0576 to 0.0584, roughly the seed spread.
- **Normalization matters only as "do it at all."** Turning scaling off costs 0.0011;
  standardized and log targets are indistinguishable on RMSE.
- **The Transformer is the least stable model**, with a seed spread nearly 4x the LSTM's
  (runs of 0.0604, 0.0582, 0.0615).

## Cost-aware PnL

![Cost-aware PnL](results/plots/spy_pnl.png)

RMSE says which forecast is closest. It does not say whether the difference is worth
anything. Each forecast is turned into a position by volatility targeting
(`position = 0.15 / forecast`, capped at 2x, lagged one day so a forecast made at *t*
earns *t+1*'s return) and charged for turnover.

| strategy | Sharpe | ann vol | vol target miss | max DD | ann turnover |
|---|---|---|---|---|---|
| *oracle* | *2.14* | *0.152* | *0.002* | *-12%* | *10.0* |
| har | 0.96 | 0.154 | 0.004 | -21% | 18.8 |
| lstm | 0.95 | 0.160 | 0.010 | -26% | 8.2 |
| gru | 0.95 | 0.155 | 0.005 | -23% | 9.8 |
| buy_and_hold | 0.87 | 0.170 | 0.020 | -34% | 0.1 |
| moving_avg | 0.79 | 0.185 | 0.035 | -39% | 2.1 |

A **perfect** volatility forecast (the oracle, which uses the future and is therefore
unattainable) would lift Sharpe from 0.87 to 2.14 and cut max drawdown from -34% to -12%.
So this is a genuinely valuable forecasting problem. Every real model captures roughly
**under 7 percent** of that available gain, and a paired block bootstrap puts every real model's
interval across zero. Only the oracle's excludes it.

### Costs flip the ranking

| cost (bps) | 0 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| har | **0.97** | 0.94 | 0.91 | 0.85 | 0.72 |
| lstm | 0.96 | **0.95** | **0.93** | **0.90** | **0.85** |
| buy_and_hold | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 |

HAR wins at zero cost but trades **2.3x more** than the LSTM (18.8 vs 8.2 annual
turnover), so it decays more than twice as fast. Solving for the crossings on a fine cost
grid:

- HAR and the LSTM swap places at **1.9 bps**.
- HAR stops beating buy-and-hold at **8.3 bps**.
- The LSTM keeps beating buy-and-hold until **17.5 bps**, roughly double HAR's tolerance.

**The LSTM's real advantage turned out to be smoothness, not accuracy.** Its forecasts
move less, so it trades less, so it survives more than twice the trading cost. No accuracy
metric in this repo could have told you that.

## What I learned

**A ranking is not a result.** The single most useful thing I added was not a model, it
was the paired fold-by-fold test. It converted "the LSTM wins" into "the LSTM wins 64% of
folds by an amount smaller than its own variation," which is a completely different claim.

**One seed is not enough, and I have the receipt.** A single-seed version of the ablation
ranked a 5-day lookback the second *best* setting. With three seeds it is the *worst*. If
I had tuned on one seed I would have shipped the wrong configuration and believed it.

**Measure the thing you will actually use.** RMSE said HAR and the LSTM were tied. Cost
sensitivity said they are tied only until about 2 bps, after which HAR degrades more than
twice as fast because it trades more than twice as much. Turnover was invisible to every
accuracy metric.

**Know the ceiling before celebrating the gain.** The oracle is worth +1.27 Sharpe. Once
you know that, "+0.08, CI [-0.09, +0.25]" reads as a rounding error rather than a win.

**The bugs that scare me are the quiet ones.** Two arrived in this project without raising
an error:

1. Querying during market hours returned an unsettled bar. That single NaN close
   propagated through the trailing windows and, because the target is shifted back by the
   horizon, silently deleted a usable row *21 days earlier*.
2. `auto_adjust=True` recomputes dividend adjustments on every download, so 3,188 of 4,166
   closes changed between two pulls taken a day apart, and two result tables built from
   different downloads were quietly incomparable.

Neither crashed. Both moved the numbers. Runs are now pinned to a frozen snapshot.

**What surprised me most:** that the honest answer was "no", and that the project got more
interesting because of it.

## How the harness avoids fooling itself

- **Expanding-window walk-forward**, never a single split. Every model is re-fit from
  scratch on every fold.
- **Embargo gap = horizon.** The target at *t* peeks 21 days ahead, so 21 rows are dropped
  between the train cutoff and the test block. Without this, training labels overlap the
  test period.
- **Scaling is fit on training rows only**, features and target alike, then applied
  forward.
- **Early-stopping validation is the time-ordered tail** of the training slice, with its
  own inner embargo. Never a random split.
- **Sequence windows are causal**, and the Transformer's unmasked attention is safe
  precisely because each window ends at the prediction day.
- **Positions are lagged** in the PnL layer, so a forecast made at *t* earns *t+1*'s return
  and pays for the trade that established it.

84 tests enforce these properties, including split discipline, train-only scaling, window
causality, and the position lag.

## Repo layout

```
src/sibyl/
  data.py        causal loading, realized vol, frozen snapshot cache
  features.py    supervised frame, forward-vol target, feature subsets
  baselines.py   naive, moving average, HAR
  windows.py     causal sequence windows, train-only scaling and normalization
  models.py      LSTM, GRU, Transformer encoder
  train.py       TorchPredictor: per-fold fit with early stopping and seed control
  backtest.py    expanding-window splits, embargo, paired comparison
  metrics.py     RMSE, MAE, directional accuracy
  ablation.py    one-factor-at-a-time grid
  pnl.py         vol targeting, transaction costs, bootstrap significance
scripts/         run_backtest.py, run_ablations.py, run_pnl.py, pull_and_plot.py
tests/           84 tests
results/         committed metrics tables and plots
notes.md         decisions log and full results with commentary
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_backtest.py --ticker SPY --start 2010-01-01 --deep      # accuracy, writes predictions
python scripts/run_pnl.py --ticker SPY --start 2010-01-01                  # cost-aware PnL
python scripts/run_ablations.py --ticker SPY --start 2010-01-01 --seeds 3  # ablations, about 45 min
python scripts/run_ablations.py --quick                                    # fast sanity run
python -m pytest tests/ -q
```

`run_pnl.py` reads the predictions written by `run_backtest.py`, so run the backtest
first. Both scripts pin a frozen price snapshot under `data/raw/` (gitignored) so repeat
runs stay comparable; pass `--no-cache` to refresh.

## Limitations and what I would do next

- **Single instrument.** Roughly 3,300 training rows is thin for a Transformer, and "not
  enough data" is currently a hypothesis I asserted rather than tested. The honest next
  step is a global model pooled across many tickers, which would multiply the training set
  by an order of magnitude.
- **The ablation is exploratory.** Its configurations are scored on the same folds used to
  report, so the best cell is optimistically biased. An unbiased version needs an inner
  selection loop that never touches the outer test folds.
- **Point forecasts only.** Volatility is used for risk management, where the tails matter
  more than the mean. Quantile forecasts would be the natural extension, and the models
  might separate on tails even though they tie on RMSE.
- **Financing is charged at zero by default** while average leverage is about 1.15, which
  mildly flatters the targeted strategies against buy-and-hold. `--financing-bps` charges
  it.

## Tech stack

Python, PyTorch, pandas, numpy, matplotlib, yfinance, pytest. No forecasting framework:
the harness is deliberately hand-rolled, because the point of the project is the
evaluation logic rather than the model zoo.

## Licence

[MIT](LICENSE) for the code, the harness, and the analysis. The cached price files
under `data/` came from Yahoo Finance via `yfinance` and stay under their original
provider's terms; they are committed so the backtest reproduces exactly, not as a
redistributable dataset.
