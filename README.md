# Sibyl: Deep-Learning Time-Series Forecasting (with proper backtesting)

> **Sibyl**: named for the ancient prophetesses. A forecaster whose real value isn't the
> prediction but the honest, walk-forward backtesting harness that refuses to fool itself.

A research-grade project that predicts a noisy real-world signal (market volatility,
energy demand, or traffic) using a deep temporal model, evaluated with rigorous
walk-forward backtesting. This is the flagship project: it closes the biggest gap in
my CV (a real train-and-evaluate story) and speaks to both my tracks at once.

## Why this project
- **Quant targets** (G-Research, Jump Trading, XTX, GSA, Citadel): forecasting +
  honest backtesting is the core skill they screen for.
- **AI/ML targets**: maps directly to ASML's "spatiotemporal forecasting" internship
  and to Mistral's "time-series analysis" line in the JD.
- Gives me a concrete PyTorch training loop, evaluation discipline, and a results
  writeup I can point interviewers to.

## What "good" looks like
The modeling is the easy part. The value is in the rigor:
- **No lookahead leakage.** Features at time t use only data available at t.
- **Walk-forward / expanding-window backtest**, not a single random split.
- **Strong baselines.** Beat naive (last value), a moving average, and a classical
  model (ARIMA or a gradient-boosted tree) before claiming the deep model helps.
- **Uncertainty + error bars**, not one lucky run. Report mean and spread over seeds.

## Tech stack
- Python, PyTorch, pandas, numpy, matplotlib.
- Models to try in order: LSTM/GRU -> Temporal Fusion Transformer or a small
  time-series Transformer. (Optional libs: `darts`, `pytorch-forecasting`.)
- Data: `yfinance` (prices/volatility), or an open energy/traffic dataset
  (e.g. UCI electricity load, PEMS traffic).

## Roadmap
- [x] **Setup & data.** Create venv, `requirements.txt`, git repo. Pull one
      dataset, plot it, define the exact prediction task (horizon, target, features).
      _Done: SPY daily bars 2010-2026, causal `src/sibyl/data.py`, overview plot in
      `results/plots/`, task pinned in `notes.md`._
- [x] **Baselines + backtest harness.** Implement walk-forward split and the
      naive / moving-average / classical baselines. This harness is the backbone of
      the whole project. Lock in metrics (RMSE, MAE, and for markets: directional
      accuracy).
      _Done: `src/sibyl/{features,baselines,backtest,metrics}.py` + `scripts/run_backtest.py`.
      Expanding-window walk-forward with an embargo gap; HAR beats naive and
      moving-average on SPY (see `results/backtest_metrics.csv`)._
- [x] **Deep model v1.** LSTM/GRU with a clean PyTorch training loop
      (early stopping, checkpointing, seed control). Compare against baselines on the
      same backtest. Be honest if it loses.
      _Done: `src/sibyl/{windows,models,train}.py` add sequence windowing (leak-free,
      train-only scaling), LSTM/GRU nets, and a `TorchPredictor` that drops into the
      same walk-forward harness. Over 53 folds the LSTM and GRU beat naive and
      moving-average clearly, but only **match** HAR: they win about 60 to 64 percent
      of folds and the average gap is well inside the noise (paired t under 1). Run
      with `python scripts/run_backtest.py --deep`; tested under `tests/`._
- [x] **Stronger model + ablations.** Add a Transformer/TFT. Ablate lookback
      window, features, and normalization. Produce plots and a results table.
      _Done: `src/sibyl/models.py` adds a small Transformer encoder (sinusoidal
      positions, last-timestep readout) and `src/sibyl/ablation.py` +
      `scripts/run_ablations.py` sweep four axes one factor at a time
      (architecture, lookback, feature subset, normalization) over multiple seeds,
      scoring every configuration on the same walk-forward folds. Results in
      `results/ablation_metrics.csv` and `results/plots/spy_ablations.png`.
      The Transformer **loses to HAR** and is the most seed-unstable model. Only the
      feature axis moves RMSE by more than seed noise. See `notes.md`._
- [x] **Cost-aware PnL.** Turn each forecast into a volatility-targeted position,
      charge for turnover, and compare against buy-and-hold and a perfect-foresight
      oracle.
      _Done: `src/sibyl/pnl.py` + `scripts/run_pnl.py`. A perfect vol forecast would
      lift Sharpe from 0.87 to 2.14, but every real model captures only ~7 percent of
      that and none beats buy-and-hold significantly (bootstrap intervals all straddle
      zero). Costs flip the ranking: HAR wins at 1 bp but trades 2.3x more than the
      LSTM, so past ~4 bps the LSTM is ahead. See `notes.md`._
- [ ] **Writeup.** README with problem, method, results table, plots, and a
      short "what I learned / what surprised me" section.

## Reproducing the results
```bash
python scripts/run_backtest.py --ticker SPY --start 2010-01-01 --deep   # headline table
python scripts/run_pnl.py --ticker SPY --start 2010-01-01               # cost-aware PnL
python scripts/run_ablations.py --ticker SPY --start 2010-01-01 --seeds 3  # ablation grid
python scripts/run_ablations.py --quick                                 # fast sanity run
python -m pytest tests/ -q                                              # test suite
```
`run_pnl.py` reads the predictions saved by `run_backtest.py`, so run the backtest first.
Both scripts pin a frozen price snapshot under `data/raw/` (gitignored) so repeat runs
are comparable; `auto_adjust` revisions and unsettled intraday bars otherwise move the
numbers between downloads. Delete the snapshot or pass `--no-cache` to refresh.

## Metrics to report
- RMSE / MAE vs every baseline, on the walk-forward backtest.
- For financial targets: directional accuracy and a simple, cost-aware backtest PnL
  (with transaction costs) so the result is not fooled by leakage.
  _Done: `scripts/run_pnl.py` scores every forecast as a volatility-targeting strategy
  net of turnover costs, against buy-and-hold and a perfect-foresight oracle._

## Pitfalls to avoid (these are the interview talking points)
- Lookahead leakage from scaling on the full series (scale per-fold instead).
- Evaluating on a single split and overfitting to it.
- Ignoring transaction costs on financial backtests.
- Reporting one seed. Always report a spread.

## Stretch goals
- Probabilistic forecasts (quantile loss) instead of point estimates.
- Multi-series / global model across many instruments.
- Compare against a simple foundation-model baseline (e.g. a pretrained TS model).

## Deliverables
- Public GitHub repo with clean README (this becomes a portfolio link on applications).
- Reproducible `requirements.txt` and a one-command run.
- Results table + plots committed to the repo.

## Do this next (first concrete actions)
1. `cd ~/Documents/sibyl && python3 -m venv .venv && source .venv/bin/activate`
2. `pip install torch pandas numpy matplotlib yfinance scikit-learn && pip freeze > requirements.txt`
3. `git init` and make the first commit.
4. Pick the target: **start with equity volatility forecasting** (best quant signal).
5. Write a 5-line problem statement at the top of a new `notes.md` before any modeling.

## How to talk about it in applications
"I built a deep-learning forecaster and, more importantly, a walk-forward backtesting
harness that stopped me from fooling myself. It only counts as an improvement if it
beats naive, moving-average, and classical baselines on out-of-sample data with costs
included." That sentence alone signals quant maturity.
