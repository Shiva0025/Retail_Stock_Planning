import math

import numpy as np
import pandas as pd

from rsp.metrics import grouped_wape, stocking_cost_provisional, wape, fill_rate, bias
from rsp.policy import q_baseline, q_safety, select_k


def test_wape_pooled_value():
    y = np.array([0, 2, 4, 4])
    yh = np.array([1, 1, 4, 6])
    assert wape(y, yh) == (1 + 1 + 0 + 2) / 10


def test_wape_is_pooled_not_mean_of_series():
    df = pd.DataFrame({"s": [0, 0, 1, 1], "y": [1, 1, 100, 100], "y_hat": [2, 2, 100, 100]})
    pooled = wape(df["y"], df["y_hat"])
    per_series = grouped_wape(df, "s")["wape"].mean()
    assert math.isclose(pooled, 2 / 202) and math.isclose(per_series, 0.5)


def test_wape_zero_denominator_is_nan_not_epsilon():
    assert math.isnan(wape([0, 0], [1, 2]))
    assert math.isnan(stocking_cost_provisional([0, 0], [1, 1]))


def test_cost_equals_wape_when_symmetric():
    y = np.array([3, 0, 5, 1])
    q = np.array([2, 1, 7, 1])
    assert math.isclose(stocking_cost_provisional(y, q, 1, 1), wape(y, q))
    assert math.isclose(stocking_cost_provisional(y, q, 2, 1), (2 * (1 + 0) + 1 * (1 + 2)) / 9)


def test_fill_rate_and_bias():
    assert math.isclose(fill_rate([4, 4], [2, 10]), 6 / 8)
    assert math.isclose(bias([2, 2], [3, 3]), 0.5)


def test_q_baseline_is_exactly_yhat():
    yh = np.array([0.0, 1.37, 5.5], np.float32)
    q = q_baseline(yh)
    assert np.array_equal(q, yh) and q is not yh


def test_safety_policy():
    yh = np.array([1.0, 0.0, 2.0])
    sd = np.array([1.0, 2.0, 0.0])
    np.testing.assert_allclose(q_safety(yh, sd, 0.0), yh)
    np.testing.assert_allclose(q_safety(yh, sd, 0.5), [1.5, 1.0, 2.0])
    assert (q_safety(yh, sd, -5) >= 0).all()


def test_select_k_prefers_more_stock_when_shortage_costly():
    rng = np.random.default_rng(0)
    y = rng.poisson(5, 20000)
    yh = np.full(len(y), 5.0)
    sd = np.full(len(y), np.sqrt(5))
    k_hi, _ = select_k(y, yh, sd, [0, 0.25, 0.5, 1.0], c_u=9, c_o=1)
    k_lo, _ = select_k(y, yh, sd, [0, 0.25, 0.5, 1.0], c_u=1, c_o=1)
    assert k_hi > k_lo
