"""Ablation grid: one knob at a time, deduplicated work, honest summary."""
import numpy as np
import pandas as pd
import pytest

from sibyl.ablation import (
    AblationConfig,
    BASE_CONFIG,
    build_grid,
    summarize_grid,
    unique_configs,
)


def test_grid_varies_exactly_one_knob_per_entry():
    for entry in build_grid(BASE_CONFIG):
        differences = [
            f
            for f in ("arch", "lookback", "features", "normalization")
            if getattr(entry.config, f) != getattr(BASE_CONFIG, f)
        ]
        assert len(differences) <= 1  # the control row differs in nothing


def test_grid_covers_every_requested_value():
    entries = build_grid(BASE_CONFIG, archs=("lstm", "gru"), lookbacks=(5, 10))
    assert {e.config.arch for e in entries if e.axis == "architecture"} == {"lstm", "gru"}
    assert {e.config.lookback for e in entries if e.axis == "lookback"} == {5, 10}


def test_reference_config_is_trained_once_but_reported_per_axis():
    entries = build_grid(BASE_CONFIG)
    base_entries = [e for e in entries if e.config == BASE_CONFIG]
    assert len({e.axis for e in base_entries}) == 4  # appears in all four tables
    assert unique_configs(entries).count(BASE_CONFIG) == 1  # trained only once


def test_unique_configs_drops_duplicates():
    a, b = AblationConfig(arch="lstm"), AblationConfig(arch="gru")
    assert unique_configs([_entry(a), _entry(b), _entry(a)]) == [a, b]


def _entry(config):
    from sibyl.ablation import GridEntry

    return GridEntry(axis="architecture", label=config.arch, config=config)


def _per_fold(seeds=(1, 2)):
    rows = []
    for seed in seeds:
        for fold in range(3):
            rows.append(
                {
                    "axis": "architecture",
                    "label": "lstm",
                    "arch": "lstm",
                    "lookback": 20,
                    "features": "all",
                    "normalization": "standard",
                    "seed": seed,
                    "fold": fold,
                    "rmse": 0.05 + 0.01 * fold + 0.001 * seed,
                    "mae": 0.04,
                    "dir_acc": 0.6,
                }
            )
    return pd.DataFrame(rows)


def test_summary_separates_fold_spread_from_seed_spread():
    table = summarize_grid(_per_fold())
    assert len(table) == 1
    row = table.iloc[0]
    assert row["folds"] == 3 and row["seeds"] == 2
    # fold spread comes from the 0.01-per-fold ramp, seed spread from the 0.001 offset.
    assert row["rmse_std"] > row["rmse_seed_std"] > 0


def test_summary_reports_no_seed_spread_for_a_single_seed():
    table = summarize_grid(_per_fold(seeds=(1,)))
    assert np.isnan(table.iloc[0]["rmse_seed_std"])


def test_config_builds_predictor_with_its_own_settings():
    torch = pytest.importorskip("torch")  # noqa: F841
    p = AblationConfig(arch="gru", lookback=7, features="har", normalization="log").build(
        "x", seed=3, max_epochs=2
    )
    assert p.arch == "gru" and p.lookback == 7 and p.seed == 3
    assert p.feature_cols == ["rv_d", "rv_w", "rv_m"]
    assert p.normalization == "log"
