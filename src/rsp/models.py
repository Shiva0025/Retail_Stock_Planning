"""Model registry.

Every model consumes the same feature matrix (numpy float32, columns = `features`) and returns
non-negative forecasts: predictions are clipped at 0 for ALL models (units sold cannot be
negative); this is the only post-processing applied to y_hat.

Evaluated model families include Decision Tree, Random Forest, AdaBoost, Gradient Boosting,
XGBoost, LightGBM, Ridge regression, and PCA pipelines.

PCA is a dimensionality reduction step, not a regressor, so it is benchmarked as a pipeline:
  numeric block -> log1p -> StandardScaler -> PCA(k)   (fitted on training rows only)
  nominal codes (dow, month, store, ...) -> one-hot   (linear pipelines) / passthrough (trees)
  binary flags -> passthrough
followed by a regressor; the SAME regressor without PCA is the controlled comparison.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .features import BINARY_FEATURES, NUMERIC_FEATURES, ONEHOT_FEATURES

# default: leave 4 logical cores free so the desktop stays responsive; override with RSP_N_JOBS
N_JOBS = int(os.environ.get("RSP_N_JOBS", max(1, (os.cpu_count() or 1) - 4)))
PREDICT_CHUNK = 250_000   # rows per predict call: bounds the temporary memory of large ensembles

BOOSTING = ["adaboost", "gradient_boosting", "xgboost", "lightgbm"]
TREE_MODELS = ["decision_tree", "random_forest"] + BOOSTING
LINEAR_MODELS = ["ridge", "pca_ridge"]
PCA_MODELS = ["pca_ridge", "pca_lightgbm"]
ML_MODELS = TREE_MODELS + ["ridge", "pca_ridge", "pca_lightgbm"]
BASELINES = ["baseline_seasonal_naive_14", "baseline_moving_avg_28"]

DISPLAY = {
    "baseline_seasonal_naive_14": "Seasonal naive y[t-14]",
    "baseline_moving_avg_28": "Moving average (28d to t-14)",
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting", "xgboost": "XGBoost", "lightgbm": "LightGBM", "ridge": "Ridge (no PCA)",
    "pca_ridge": "PCA + Ridge", "pca_lightgbm": "PCA + LightGBM",
}
# threads each implementation actually uses (sklearn DT / AdaBoost / GBR are single-threaded)
THREADS = {"decision_tree": 1, "random_forest": N_JOBS, "adaboost": 1, "gradient_boosting": 1,
           "xgboost": N_JOBS, "lightgbm": N_JOBS, "ridge": 1, "pca_ridge": 1, "pca_lightgbm": N_JOBS}


def _cols(features, subset):
    return [features.index(c) for c in subset if c in features]


def _log1p_nonneg(x):
    return np.log1p(np.clip(x, 0, None))


def preprocessor(features: list[str], n_components, onehot: bool, seed: int, use_pca: bool) -> ColumnTransformer:
    num = [("log1p", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
           ("scale", StandardScaler())]
    if use_pca:
        num.append(("pca", PCA(n_components=n_components, random_state=seed, svd_solver="full")))
    nominal = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32) if onehot else "passthrough"
    return ColumnTransformer([
        ("num", Pipeline(num), _cols(features, NUMERIC_FEATURES)),
        ("nominal", nominal, _cols(features, ONEHOT_FEATURES)),
        ("binary", "passthrough", _cols(features, BINARY_FEATURES)),
    ], remainder="drop")


def make_model(name: str, params: dict, features: list[str], seed: int):
    p = dict(params)
    if name == "decision_tree":
        return DecisionTreeRegressor(random_state=seed, **p)
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=N_JOBS, **p)
    if name == "adaboost":
        base = DecisionTreeRegressor(max_depth=p.pop("base_max_depth"), min_samples_leaf=p.pop("base_min_samples_leaf"),
                                     random_state=seed)
        return AdaBoostRegressor(estimator=base, random_state=seed, **p)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=seed, n_jobs=N_JOBS, tree_method="hist", **p)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=seed, n_jobs=N_JOBS, verbose=-1, **p)
    if name == "ridge":
        return Pipeline([("prep", preprocessor(features, None, True, seed, use_pca=False)),
                         ("reg", Ridge(alpha=p["alpha"]))])
    if name == "pca_ridge":
        return Pipeline([("prep", preprocessor(features, p["n_components"], True, seed, use_pca=True)),
                         ("reg", Ridge(alpha=p["alpha"]))])
    if name == "pca_lightgbm":
        from lightgbm import LGBMRegressor
        lgb = {k: v for k, v in p.items() if k != "n_components"}
        return Pipeline([("prep", preprocessor(features, p["n_components"], False, seed, use_pca=True)),
                         ("reg", LGBMRegressor(random_state=seed, n_jobs=N_JOBS, verbose=-1, **lgb))])
    raise KeyError(name)


def load_model(path):
    """Load a serialized model, repairing cross-platform XGBoost RNG streams if needed."""
    import joblib

    try:
        return joblib.load(path)
    except Exception as exc:
        if "input stream corrupted" not in str(exc):
            raise

    import re
    import xgboost as xgb

    captured: dict[str, bytes] = {}
    orig_setstate = xgb.Booster.__setstate__

    def _capture(self, state):
        captured["buf"] = bytes(state["handle"])
        self.__dict__.update({**state, "handle": None})

    try:
        xgb.Booster.__setstate__ = _capture
        model = joblib.load(path)
    finally:
        xgb.Booster.__setstate__ = orig_setstate

    # Replace platform-specific C++ mt19937 state string with a locally valid buffer
    probe = xgb.XGBRegressor(n_estimators=1, max_depth=1, tree_method="hist", random_state=42)
    probe.fit(np.zeros((4, 2), dtype=np.float32), np.zeros(4, dtype=np.float32))
    local_raw = bytes(probe.get_booster().__getstate__()["handle"])
    m_loc = re.search(rb"rng_stateSL(.{8})", local_raw)
    m_src = re.search(rb"rng_stateSL(.{8})", captured.get("buf", b""))
    if not m_loc or not m_src:
        raise ValueError(f"Failed to normalize serialized XGBoost stream for {path}")
    ln_loc = int.from_bytes(m_loc.group(1), "big")
    ln_src = int.from_bytes(m_src.group(1), "big")
    rep = b"rng_stateSL" + m_loc.group(1) + local_raw[m_loc.end():m_loc.end() + ln_loc]
    patched = bytearray(captured["buf"][:m_src.start()] + rep + captured["buf"][m_src.end() + ln_src:])
    booster = xgb.Booster()
    booster.__setstate__({"handle": patched})
    model._Booster = booster
    return model


def predict(model, X: np.ndarray) -> np.ndarray:
    """Forecast with non-negativity clipping (applied identically to every model)."""
    out = np.empty(len(X), np.float32)
    for a in range(0, len(X), PREDICT_CHUNK):
        out[a:a + PREDICT_CHUNK] = np.clip(np.asarray(model.predict(X[a:a + PREDICT_CHUNK]), dtype=np.float64), 0, None)
    return out


def baseline_predict(name: str, X: np.ndarray, features: list[str]) -> np.ndarray:
    """Leakage-safe naive forecasts; inputs already include the deterministic short-history fallback."""
    if name == "baseline_seasonal_naive_14":
        return X[:, features.index("lag_14")].astype(np.float32)        # same weekday, 2 weeks back
    if name == "baseline_moving_avg_28":
        return X[:, features.index("rmean_28")].astype(np.float32)      # mean of 28 days ending t-14
    raise KeyError(name)


def pca_info(model) -> dict | None:
    """Explained-variance information of a fitted PCA pipeline."""
    try:
        pca = model.named_steps["prep"].named_transformers_["num"].named_steps["pca"]
    except (AttributeError, KeyError):
        return None
    return {"n_components": int(pca.n_components_), "n_input_numeric": int(pca.n_features_in_),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "cumulative": np.cumsum(pca.explained_variance_ratio_).tolist()}


def expand_grid(spec: dict) -> list[dict]:
    import itertools
    fixed = spec.get("fixed", {}) or {}
    grid = spec.get("grid", {}) or {}
    keys = list(grid)
    combos = itertools.product(*[grid[k] for k in keys]) if keys else [()]
    return [{**fixed, **dict(zip(keys, c))} for c in combos]
