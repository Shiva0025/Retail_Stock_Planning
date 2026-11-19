"""Calendar-based lags, rolling windows, cutoffs and the core leakage test."""
import copy

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from rsp.data import M5Data
from rsp.features import ALL_FEATURES, FeatureBuilder, LAGS, sample_training_pairs

H = 14


def test_lags_are_calendar_days(synth):
    fb = FeatureBuilder(synth, H)
    t = 600
    df = fb.build_day(t, fallback=False)
    for k in LAGS:
        np.testing.assert_array_equal(df[f"lag_{k}"].to_numpy(), synth.Y[:, t - k])
    # lag_14 is the same weekday as the target day
    assert synth.calendar["dow"].iloc[t] == synth.calendar["dow"].iloc[t - 14]


def test_rolling_windows_end_at_origin(synth):
    fb = FeatureBuilder(synth, H)
    t = 600
    o = t - H
    df = fb.build_day(t, fallback=False)
    for w in (7, 28, 56, 182):
        exp = np.nanmean(synth.Y[:, o - w + 1:o + 1], axis=1)
        np.testing.assert_allclose(df[f"rmean_{w}"].to_numpy(), exp, rtol=1e-5)
    np.testing.assert_allclose(df["rstd_28"], np.nanstd(synth.Y[:, o - 27:o + 1], axis=1), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(df["exp_mean"], np.nanmean(synth.Y[:, :o + 1], axis=1), rtol=1e-5)
    np.testing.assert_array_equal(df["hist_len"], (~np.isnan(synth.Y[:, :o + 1])).sum(1))


def test_missing_before_launch_is_not_zero(synth):
    fb = FeatureBuilder(synth, H)
    # series 4 launches at day 400: at t=405 it has no history at origin 391
    df = fb.build_day(405, np.array([4]), fallback=False)
    assert df["hist_len"].iloc[0] == 0 and np.isnan(df["rmean_28"].iloc[0])
    df2 = fb.build_day(405, np.array([4]), fallback=True)
    assert df2["rmean_28"].iloc[0] == 0 and df2["lag_14"].iloc[0] == 0   # documented fallback


def test_price_uses_completed_week(synth):
    fb = FeatureBuilder(synth, H)
    t = 600
    o = t - H
    pw = 7 * ((o + 1) // 7 - 1)
    assert pw + 6 <= o                         # the whole price week is finished at the origin
    df = fb.build_day(t, fallback=False)
    np.testing.assert_array_equal(df["price_origin"], synth.price[:, pw])


def _perturbed(data: M5Data, after: int, seed=1) -> M5Data:
    Y = data.Y.copy()
    rng = np.random.default_rng(seed)
    valid = ~np.isnan(Y[:, after:])
    Y[:, after:] = np.where(valid, rng.poisson(50, size=Y[:, after:].shape), np.nan)
    P = data.price.copy()
    P[:, after:] *= 3.0
    d = copy.copy(data)
    d.Y, d.price = Y, P
    return d


@pytest.mark.parametrize("t", [300, 420, 700, 799])
def test_leakage_features_and_prediction_unchanged(synth, t):
    """Changing every outcome (and price) after the origin t-14 must not change the forecast."""
    o = t - H
    base = FeatureBuilder(synth, H).build_day(t)
    pert = FeatureBuilder(_perturbed(synth, o + 1), H).build_day(t)
    np.testing.assert_array_equal(base[ALL_FEATURES].to_numpy(), pert[ALL_FEATURES].to_numpy())
    # and through a fitted model
    fb = FeatureBuilder(synth, H)
    tr = fb.build(pairs={d: np.arange(synth.S) for d in range(400, 600)})
    model = DecisionTreeRegressor(max_depth=6, random_state=0).fit(tr[ALL_FEATURES].to_numpy(), fb.target(tr))
    np.testing.assert_array_equal(model.predict(base[ALL_FEATURES].to_numpy()), model.predict(pert[ALL_FEATURES].to_numpy()))


def test_leakage_test_is_sensitive(synth):
    """Sanity: perturbing the origin day itself DOES change features (so the test above has teeth)."""
    t = 600
    base = FeatureBuilder(synth, H).build_day(t)
    pert = FeatureBuilder(_perturbed(synth, t - H), H).build_day(t)
    assert not np.array_equal(base[ALL_FEATURES].to_numpy(), pert[ALL_FEATURES].to_numpy())


def test_origin_bounds(synth):
    fb = FeatureBuilder(synth, H)
    with pytest.raises(ValueError):
        fb.build_day(10)                        # origin before day 0
    with pytest.raises(ValueError):
        fb.build_day(synth.D + H)               # origin after last observed day
    fb.build_day(synth.D + H - 1)               # last genuine future day is fine


def test_training_targets_respect_cutoff(synth):
    pairs = sample_training_pairs(synth, cutoff_idx=626, window_days=300, n_rows=500, seed=0)
    days = np.array(list(pairs))
    assert days.max() <= 626 and days.min() >= 627 - 300
    for t, rows in pairs.items():
        assert not np.isnan(synth.Y[rows, t]).any()


def test_subset_builder_matches_full(synth):
    """The UI builds features from the series' item + store-dept group only; must equal the full build."""
    full = FeatureBuilder(synth, H).build_day(650)
    s = 2
    m = synth.meta
    r = m.iloc[s]
    rows = np.flatnonzero(((m["item_id"] == r["item_id"]) |
                           ((m["store_id"] == r["store_id"]) & (m["dept_id"] == r["dept_id"]))).to_numpy())
    sub = FeatureBuilder(synth, H, rows=rows).build_day(650, np.array([int(np.flatnonzero(rows == s)[0])]))
    np.testing.assert_allclose(sub[ALL_FEATURES].to_numpy()[0], full[ALL_FEATURES].to_numpy()[s], rtol=1e-6)
