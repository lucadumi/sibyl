"""Walk-forward split discipline: no train/test overlap, embargo respected."""
import numpy as np
import pandas as pd

from sibyl.backtest import expanding_splits, paired_comparison


def test_expanding_splits_no_overlap_and_embargo():
    n, initial, step, embargo = 1000, 300, 60, 21
    prev_test_end = None
    for tr, te in expanding_splits(n, initial, step, embargo):
        # train is strictly before the test block, with an embargo gap between.
        assert tr[-1] < te[0]
        assert te[0] - tr[-1] - 1 == embargo
        # both index blocks are contiguous ranges.
        assert np.array_equal(tr, np.arange(tr[0], tr[-1] + 1))
        assert np.array_equal(te, np.arange(te[0], te[-1] + 1))
        # test blocks march forward without overlapping.
        if prev_test_end is not None:
            assert te[0] >= prev_test_end
        prev_test_end = te[-1] + 1


def test_expanding_splits_train_window_grows():
    sizes = [len(tr) for tr, _ in expanding_splits(1000, 300, 60, 21)]
    assert sizes == sorted(sizes)
    assert len(sizes) > 1


def _folds(har, challenger, name="lstm"):
    rows = []
    for fold, (h, c) in enumerate(zip(har, challenger)):
        rows.append({"fold": fold, "model": "har", "rmse": h})
        rows.append({"fold": fold, "model": name, "rmse": c})
    return pd.DataFrame(rows)


def test_paired_comparison_scores_a_consistent_winner():
    # the challenger is better on every fold by the same margin.
    out = paired_comparison(_folds([0.06] * 5, [0.05] * 5))
    row = out.iloc[0]
    assert row["model"] == "lstm"
    assert row["beats_har_pct"] == 1.0
    assert np.isclose(row["mean_diff"], 0.01)
    assert row["folds"] == 5


def test_paired_comparison_flags_a_loser_with_negative_diff():
    out = paired_comparison(_folds([0.05] * 4, [0.06] * 4))
    assert out.iloc[0]["mean_diff"] < 0
    assert out.iloc[0]["beats_har_pct"] == 0.0


def test_paired_comparison_separates_win_rate_from_mean_gap():
    """Winning most folds is not the same as winning on average.

    Here the challenger wins 3 of 4 folds by a hair and loses one badly, so the
    win rate is high while the mean difference is negative. Reporting both is
    the point.
    """
    out = paired_comparison(_folds([0.051, 0.051, 0.051, 0.020], [0.050, 0.050, 0.050, 0.080]))
    row = out.iloc[0]
    assert row["beats_har_pct"] == 0.75
    assert row["mean_diff"] < 0


def test_paired_comparison_is_empty_without_the_baseline():
    frame = pd.DataFrame([{"fold": 0, "model": "lstm", "rmse": 0.05}])
    assert paired_comparison(frame, baseline="har").empty
