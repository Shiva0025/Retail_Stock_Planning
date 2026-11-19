import math

import numpy as np
import pandas as pd

from rsp.metrics import grouped_wape, nsc, wape, fill_rate, bias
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
    assert math.isnan(nsc([0, 0], [1, 1]))


def test_cost_equals_wape_when_symmetric():
    y = np.array([3, 0, 5, 1])
    q = np.array([2, 1, 7, 1])
    assert math.isclose(nsc(y, q, 1, 1), wape(y, q))
    assert math.isclose(nsc(y, q, 2, 1), (2 * (1 + 0) + 1 * (1 + 2)) / 9)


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


def _toy_meta():
    rows = [(i, s) for i in ["FOODS_1_001", "HOBBIES_1_001"] for s in ["CA_1", "TX_1"]]
    return pd.DataFrame({"item_id": [i for i, _ in rows], "dept_id": [i[:-4] for i, _ in rows],
                         "cat_id": [i.split("_")[0] for i, _ in rows], "store_id": [s for _, s in rows],
                         "state_id": [s[:2] for _, s in rows]})


def test_wrmsse_perfect_forecast_is_zero_and_levels_sum():
    from rsp.metrics import m5_aggregation_matrix, wrmsse
    rng = np.random.default_rng(0)
    meta = _toy_meta()
    A, lvl = m5_aggregation_matrix(meta)
    assert A.shape[1] == 4 and len(set(lvl)) == 12
    assert np.allclose(A[lvl == 0].toarray(), 1)                    # level 1 = total of all series
    train = rng.poisson(3, (4, 100)).astype(float)
    act = rng.poisson(3, (4, 28)).astype(float)
    score, per = wrmsse(train, np.ones(4), act, act, A, lvl)
    assert score == 0 and len(per) == 12
    worse, _ = wrmsse(train, np.ones(4), act, act + 1, A, lvl)
    assert worse > 0


def test_wrmsse_scale_matches_hand_computation():
    from rsp.metrics import m5_aggregation_matrix, wrmsse
    meta = _toy_meta().iloc[:1]
    A, lvl = m5_aggregation_matrix(meta)
    train = np.array([[0, 0, 2, 4, 2, 4]], float)          # scale from first sale: diffs 2,-2,2 -> mean sq 4
    act = np.array([[3, 3]], float)
    fc = np.array([[1, 1]], float)                          # mse 4 -> rmsse 1 on every level
    score, per = wrmsse(train, np.ones(1), act, fc, A, lvl)
    assert np.isclose(score, 1.0) and all(np.isclose(v, 1.0) for v in per.values())
