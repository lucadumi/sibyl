"""One-factor-at-a-time ablations for the neural volatility models.

An ablation here means: hold one reference configuration fixed, change exactly
one knob, and rerun the *entire* walk-forward backtest. Changing one thing at a
time is what makes the result attributable; a full grid search would tell us
which corner won but not which choice earned it.

Four axes are covered:

* **architecture** - LSTM vs GRU vs a small Transformer.
* **lookback** - how many past days the window carries.
* **features** - which of the trailing-vol columns the model may see.
* **normalization** - standardized target, log target, or no scaling at all.

Every configuration is scored on the same folds by the same harness, so the
numbers are directly comparable, and each is re-fit per fold exactly like the
headline models (no shortcuts that would flatter the ablation).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sibyl.backtest import run_backtest
from sibyl.features import resolve_features
from sibyl.train import TorchPredictor

# Axis values swept by default.
ARCH_VALUES = ("lstm", "gru", "transformer")
LOOKBACK_VALUES = (5, 10, 20, 40, 60)
FEATURE_VALUES = ("all", "har", "no_quarterly", "no_smoothed", "level_only")
NORMALIZATION_VALUES = ("standard", "log", "none")


@dataclass(frozen=True)
class AblationConfig:
    """One fully specified model setup (the unit that gets backtested)."""

    arch: str = "lstm"
    lookback: int = 20
    features: str = "all"
    normalization: str = "standard"

    def build(self, name: str, seed: int, max_epochs: int) -> TorchPredictor:
        return TorchPredictor(
            arch=self.arch,
            name=name,
            lookback=self.lookback,
            feature_cols=resolve_features(self.features),
            normalization=self.normalization,
            max_epochs=max_epochs,
            seed=seed,
        )


@dataclass(frozen=True)
class GridEntry:
    """A configuration plus the axis/label it is reported under.

    The reference configuration deliberately appears once per axis, so each
    ablation table reads as a self-contained comparison including its control.
    """

    axis: str
    label: str
    config: AblationConfig


BASE_CONFIG = AblationConfig()


def build_grid(
    base: AblationConfig = BASE_CONFIG,
    archs: Sequence[str] = ARCH_VALUES,
    lookbacks: Sequence[int] = LOOKBACK_VALUES,
    feature_sets: Sequence[str] = FEATURE_VALUES,
    normalizations: Sequence[str] = NORMALIZATION_VALUES,
) -> List[GridEntry]:
    """Expand the four axes around ``base``, varying one knob at a time."""
    entries: List[GridEntry] = []
    for arch in archs:
        entries.append(GridEntry("architecture", arch, replace(base, arch=arch)))
    for lb in lookbacks:
        entries.append(GridEntry("lookback", f"lookback={lb}", replace(base, lookback=lb)))
    for fs in feature_sets:
        entries.append(GridEntry("features", f"features={fs}", replace(base, features=fs)))
    for nz in normalizations:
        entries.append(GridEntry("normalization", f"norm={nz}", replace(base, normalization=nz)))
    return entries


def unique_configs(entries: Sequence[GridEntry]) -> List[AblationConfig]:
    """Distinct configurations in the grid (what actually has to be trained)."""
    seen: List[AblationConfig] = []
    for e in entries:
        if e.config not in seen:
            seen.append(e.config)
    return seen


def run_grid(
    frame: pd.DataFrame,
    entries: Sequence[GridEntry],
    seeds: Sequence[int] = (1337,),
    max_epochs: int = 80,
    initial: int = 756,
    step: int = 63,
    embargo: int = 21,
    verbose: bool = True,
) -> pd.DataFrame:
    """Backtest every configuration in the grid and return per-fold records.

    Each distinct configuration is trained once per seed and its per-fold scores
    are reused for every axis that references it, so the reference setup is not
    paid for four times.
    """
    cache: Dict[Tuple[AblationConfig, int], pd.DataFrame] = {}
    todo = unique_configs(entries)
    for i, config in enumerate(todo, start=1):
        for seed in seeds:
            started = time.time()
            predictors = {"model": (lambda c=config, s=seed: c.build("model", s, max_epochs))}
            per_fold, _ = run_backtest(
                frame, predictors, initial=initial, step=step, embargo=embargo
            )
            per_fold = per_fold.drop(columns=["model"])
            per_fold["seed"] = seed
            cache[(config, seed)] = per_fold
            if verbose:
                elapsed = time.time() - started
                print(
                    f"  [{i}/{len(todo)}] {config.arch} lb={config.lookback} "
                    f"feat={config.features} norm={config.normalization} seed={seed}: "
                    f"rmse={per_fold['rmse'].mean():.5f} ({elapsed:.0f}s)",
                    flush=True,
                )

    records: List[pd.DataFrame] = []
    for entry in entries:
        for seed in seeds:
            block = cache[(entry.config, seed)].copy()
            block["axis"] = entry.axis
            block["label"] = entry.label
            block["arch"] = entry.config.arch
            block["lookback"] = entry.config.lookback
            block["features"] = entry.config.features
            block["normalization"] = entry.config.normalization
            records.append(block)
    return pd.concat(records, ignore_index=True)


def summarize_grid(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-fold records to one row per (axis, label).

    ``rmse_std`` is the spread *across folds* (how much the score moves over
    time) while ``rmse_seed_std`` is the spread *across seeds* of the fold mean
    (how much of the score is luck of initialization). They answer different
    questions and a result is only trustworthy when both are small relative to
    the gap being claimed.
    """
    keys = ["axis", "label", "arch", "lookback", "features", "normalization"]
    rows: List[dict] = []
    for key, block in per_fold.groupby(keys, sort=False):
        by_seed = block.groupby("seed")["rmse"].mean()
        rows.append(
            {
                **dict(zip(keys, key)),
                "rmse_mean": block["rmse"].mean(),
                "rmse_std": block["rmse"].std(),
                "rmse_seed_std": float(by_seed.std()) if len(by_seed) > 1 else np.nan,
                "mae_mean": block["mae"].mean(),
                "dir_acc_mean": block["dir_acc"].mean(),
                "seeds": int(block["seed"].nunique()),
                "folds": int(block["fold"].nunique()),
            }
        )
    out = pd.DataFrame(rows)
    axis_order = {a: i for i, a in enumerate(out["axis"].unique())}
    return out.sort_values(
        ["axis", "rmse_mean"], key=lambda s: s.map(axis_order) if s.name == "axis" else s
    ).reset_index(drop=True)


def reference_rmse(
    frame: pd.DataFrame,
    initial: int = 756,
    step: int = 63,
    embargo: int = 21,
    name: str = "har",
) -> Optional[float]:
    """Mean per-fold RMSE of a baseline, used as the bar the ablation is read against."""
    from sibyl.baselines import DEFAULT_BASELINES

    if name not in DEFAULT_BASELINES:
        return None
    per_fold, _ = run_backtest(
        frame, {name: DEFAULT_BASELINES[name]}, initial=initial, step=step, embargo=embargo
    )
    return float(per_fold["rmse"].mean())
