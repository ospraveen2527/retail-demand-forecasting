import numpy as np
import pytest

from src import metrics as M


def test_mae_and_bias():
    assert M.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert M.bias([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)          # over-forecast
    assert M.bias([4, 4], [1, 3]) == pytest.approx(-2.0)


def test_naive_scale_hand_computed():
    # diffs 1,2,3 -> squares 1,4,9 -> mean 14/3
    assert M.naive_scale([1, 2, 4, 7]) == pytest.approx(14 / 3)


def test_rmsse_hand_computed():
    # mse = (1^2 + 2^2)/2 = 2.5 ; scale = 14/3 ; rmsse = sqrt(2.5 / (14/3))
    assert M.rmsse([3, 5], [2, 7], [1, 2, 4, 7]) == pytest.approx(np.sqrt(2.5 / (14 / 3)))


def test_rmsse_perfect_and_flat_history():
    assert M.rmsse([3, 5], [3, 5], [1, 2, 4, 7]) == 0.0
    assert np.isnan(M.rmsse([1], [1], [2, 2, 2]))                         # zero scale -> undefined


def test_interval_metrics():
    assert M.interval_coverage([1, 5, 9], [0, 0, 0], [2, 4, 10]) == pytest.approx(2 / 3)
    assert M.interval_width([0, 1], [2, 5]) == pytest.approx(3.0)


def test_pinball():
    # y=10,q=7,a=.9 -> 0.9*3 ; y=4,q=7 -> 0.1*3
    assert M.pinball([10, 4], [7, 7], 0.9) == pytest.approx((2.7 + 0.3) / 2)
