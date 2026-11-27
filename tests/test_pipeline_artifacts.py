"""Split boundaries, coverage, saved predictions, model I/O and the UI — using smoke artifacts."""
import joblib
import numpy as np
import pandas as pd

from rsp import models as M
from rsp.config import load_json
from rsp.data import load_data
from rsp.features import ALL_FEATURES
from rsp.forecast import ForecastError, Forecaster
from rsp.pipeline import Ctx


def test_split_boundaries(smoke_cfg):
    sp = load_data(smoke_cfg).split
    D = sp["D"]
    assert D == 1941 and sp["n_test"] == round(0.1 * D) == 194
    assert sp["test"]["end_idx"] == D - 1 and sp["test"]["start_idx"] == D - sp["n_test"]
    assert sp["validation"]["end_idx"] + 1 == sp["test"]["start_idx"]
    assert sp["train"]["end_idx"] + 1 == sp["validation"]["start_idx"]
    for w in ("validation", "test"):
        assert sp[w]["fit_target_cutoff_idx"] == sp[w]["start_idx"] - 14
    assert sp["test"]["start_date"] == "2015-11-11" and sp["last_date"] == "2016-05-22"


def test_data_validation_passed(smoke_cfg):
    v = load_json(smoke_cfg.results / "data_validation.json")
    assert v["all_passed"] and v["series_date_keys_unique"] and v["units_sold_on_unlisted_days"] == 0


def test_feature_cache_respects_cutoffs(smoke_cfg):
    ctx = Ctx(smoke_cfg)
    sp = ctx.data.split
    tr = ctx.features("train_val")
    assert tr.t.max() <= sp["validation"]["fit_target_cutoff_idx"]
    trf = ctx.features("train_final")
    assert trf.t.max() <= sp["test"]["fit_target_cutoff_idx"]
    va = ctx.features("val", with_target=False)
    assert va.t.min() == sp["validation"]["start_idx"] and va.t.max() == sp["validation"]["end_idx"]


def test_complete_eligible_test_coverage(smoke_cfg):
    data = load_data(smoke_cfg)
    elig = data.eligible_series("test")
    T = data.split["test"]["start_idx"]
    expected = int((~np.isnan(data.Y[elig, T:])).sum())
    excluded = set(data.meta.loc[~elig, "id"])
    keys = None
    for m in M.BASELINES + M.ML_MODELS:
        allp = pd.read_parquet(smoke_cfg.preds_out / "test" / f"{m}.parquet")
        # every listed test row of EVERY series gets a forecast (task §2) ...
        assert len(allp) == int((~np.isnan(data.Y[:, T:])).sum())
        assert (allp.loc[~allp["evaluated"], "series_id"].astype(str).isin(excluded)).all()
        # ... but only eligible rows are evaluated (hold-out rule §4.4)
        p = allp[allp["evaluated"]].reset_index(drop=True)
        assert len(p) == expected == data.split["test_eligible_rows"]
        assert not p["y_hat"].isna().any() and (p["y_hat"] >= 0).all()
        assert np.array_equal(p["q_baseline"].to_numpy(), p["y_hat"].to_numpy())      # q = y_hat exactly
        assert ((p["target_date"] - p["forecast_origin"]).dt.days == 14).all()
        assert not (set(p["series_id"].astype(str)) & excluded)    # excluded series never evaluated
        k = p[["series_id", "target_date"]].astype(str).agg("|".join, axis=1)
        assert k.is_unique
        keys = k if keys is None else keys
        assert keys.equals(k)                                                          # same rows for every model


def test_model_save_load_roundtrip(smoke_cfg):
    ctx = Ctx(smoke_cfg)
    va = ctx.features("val", with_target=False)
    X = va.X[:2000]
    for m in M.ML_MODELS:
        model = joblib.load(smoke_cfg.models_out / "final" / f"{m}.joblib")
        a = M.predict(model, X)
        joblib.dump(model, smoke_cfg.path("artifact_dir") / "_tmp.joblib")
        b = M.predict(joblib.load(smoke_cfg.path("artifact_dir") / "_tmp.joblib"), X)
        np.testing.assert_array_equal(a, b)


def test_forecaster_matches_saved_backtest(smoke_cfg):
    fc = Forecaster(smoke_cfg)
    spec = load_json(smoke_cfg.results / "frozen_spec.json")
    model = spec["preferred_model"]
    p = pd.read_parquet(smoke_cfg.preds_out / "test" / f"{model}.parquet")
    p = p[p["evaluated"]]
    for _, r in p.sample(5, random_state=0).iterrows():
        res = fc.forecast(str(r["series_id"]), r["target_date"], model)
        assert np.isclose(res.y_hat, r["y_hat"], rtol=1e-5, atol=1e-5)
        assert res.q_baseline == res.y_hat
        assert res.actual == r["y"] and "backtest" in res.mode


def test_forecaster_future_and_unsupported(smoke_cfg):
    fc = Forecaster(smoke_cfg)
    sid = fc.data.meta["id"].iloc[0]
    res = fc.forecast(sid, "2016-06-01", "lightgbm")
    assert res.actual is None and "future" in res.mode and str(res.forecast_origin.date()) == "2016-05-18"
    for bad in ("2014-01-01", "2016-06-10"):
        try:
            fc.forecast(sid, bad, "lightgbm")
            raise AssertionError("should fail")
        except ForecastError:
            pass


def test_streamlit_app_all_pages(smoke_cfg):
    """Every page renders from real artifacts without exceptions; live inference works from the UI."""
    import os
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    os.environ["RSP_CONFIG"] = "configs/smoke.yaml"
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=180).run()
    assert not at.exception, at.exception
    pages = at.sidebar.radio[0].options
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
    at.sidebar.radio[0].set_value("Live inference").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("future forecast" in str(x.value) for x in at.success), "future-forecast label missing"
    assert any(m.label.startswith("Forecast") for m in at.metric)
