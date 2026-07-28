"""Walk-forward split discipline: no train/test overlap, embargo respected."""
import numpy as np

from sibyl.backtest import expanding_splits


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
