"""Build a Kaggle M5-Accuracy submission (kaggle/submission.csv) from our pipeline, and score the
public part locally with the official metric (WRMSSE).

Kaggle protocol (different from our project's protocol):
  * one forecast origin, 28 days ahead (F1..F28)
  * `_validation` rows: d_1914..d_1941 (origin = end of d_1913; ground truth is in our data)
  * `_evaluation` rows: d_1942..d_1969 (origin = end of d_1941; truth only on Kaggle)

Our features need sales up to t-h. With one origin O, day O+k is reachable by
  * the h=14 model for k = 1..14   (its origin t-14 <= O)
  * an h=28 model for k = 15..28   (its origin t-28 <= O)
Both models use the frozen LightGBM hyperparameters from results/full/frozen_spec.json and are trained
only on targets <= O. So the `_validation` forecasts never see d_1914..d_1941: their local score is honest.

Run (about 2-3 min, < 3 GB RAM):
    systemd-run --user --scope -p MemoryMax=5G .venv/bin/python kaggle/make_submission.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsp import models as M  # noqa: E402
from rsp.config import load_config, load_json  # noqa: E402
from rsp.data import load_data  # noqa: E402
from rsp.features import ALL_FEATURES, FeatureBuilder, sample_training_pairs  # noqa: E402
from rsp.metrics import m5_aggregation_matrix as aggregation_matrix, wrmsse  # noqa: E402

OUT = ROOT / "kaggle"
H = 28


def fit_lgbm(fb: FeatureBuilder, data, h: int, cutoff: int, cfg, params: dict):
    fb.h = h
    pairs = sample_training_pairs(data, cutoff, cfg.training["window_days"], cfg.training["n_rows"], cfg.seed, h)
    df = fb.build(pairs=pairs)
    X = np.ascontiguousarray(df[ALL_FEATURES].to_numpy(np.float32))
    y = fb.target(df)
    model = M.make_model("lightgbm", params, ALL_FEATURES, cfg.seed)
    model.fit(X, y)
    return model


def forecast_28(fb: FeatureBuilder, data, origin: int, cfg, params: dict) -> np.ndarray:
    """[S, 28] forecasts for days origin+1 .. origin+28, using only targets/features <= origin."""
    t0 = time.perf_counter()
    m14 = fit_lgbm(fb, data, 14, origin, cfg, params)
    m28 = fit_lgbm(fb, data, 28, origin, cfg, params)
    out = np.zeros((data.S, H), np.float32)
    rows = np.arange(data.S)
    for k in range(1, H + 1):
        t = origin + k
        h, model = (14, m14) if k <= 14 else (28, m28)
        fb.h = h
        X = np.ascontiguousarray(fb.build_day(t, rows)[ALL_FEATURES].to_numpy(np.float32))
        out[:, k - 1] = M.predict(model, X)
    print(f"  origin d_{origin + 1}: 2 models + 28 days in {time.perf_counter() - t0:.0f}s")
    return out


def main():
    cfg = load_config("configs/full.yaml")
    spec = load_json(cfg.results / "frozen_spec.json")
    params = spec["best_params"]["lightgbm"]
    data = load_data(cfg)
    assert data.S == 30490, "use the full prepared data (configs/full.yaml)"
    fb = FeatureBuilder(data, 14)
    D = data.D                                          # 1941 observed days -> last idx 1940

    print("validation rows (origin d_1913, truth d_1914..d_1941 known locally)")
    val_origin = D - 28 - 1                             # idx 1912 = d_1913
    f_val = forecast_28(fb, data, val_origin, cfg, params)
    print("evaluation rows (origin d_1941, truth only on Kaggle)")
    f_eval = forecast_28(fb, data, D - 1, cfg, params)

    # ---- submission file in sample_submission order ----
    sub = pd.read_csv(cfg.path("data_dir") / "sample_submission.csv", usecols=["id"])
    base = data.meta["id"].str.replace("_evaluation", "", regex=False).to_numpy()
    cols = [f"F{i}" for i in range(1, H + 1)]
    val = pd.DataFrame(f_val, columns=cols)
    val.insert(0, "id", base + "_validation")
    ev = pd.DataFrame(f_eval, columns=cols)
    ev.insert(0, "id", base + "_evaluation")
    out = sub.merge(pd.concat([val, ev]), on="id", how="left")
    assert len(out) == 60980 and not out[cols].isna().any().any(), "submission incomplete"
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "submission.csv", index=False, float_format="%.4f")
    print("wrote", OUT / "submission.csv", out.shape)

    # ---- local WRMSSE for the validation rows (public-leaderboard equivalent) ----
    Y = np.nan_to_num(np.asarray(data.Y), nan=0.0)          # pre-launch = 0 units, as in the Kaggle files
    train = Y[:, :val_origin + 1]
    actual = Y[:, val_origin + 1: val_origin + 29]
    price = np.nan_to_num(np.asarray(data.price[:, val_origin - 27: val_origin + 1]), nan=0.0)
    dollars = (Y[:, val_origin - 27: val_origin + 1] * price).sum(1)
    A, lvl = aggregation_matrix(data.meta)
    score, per = wrmsse(train, dollars, actual, f_val, A, lvl)
    # reference: 28-day moving average at the origin, repeated for 28 days
    ma = np.repeat(train[:, -28:].mean(1, keepdims=True), 28, axis=1)
    score_ma, _ = wrmsse(train, dollars, actual, ma, A, lvl)
    wape = float(np.abs(actual - f_val).sum() / actual.sum())
    res = {"local_public_WRMSSE_ours": score, "local_public_WRMSSE_moving_average_28": score_ma,
           "per_level_ours": per, "WAPE_validation_rows_ours": wape,
           "note": "validation rows d_1914..d_1941 scored locally with the M5 WRMSSE; evaluation rows are scored "
                   "only by Kaggle (private leaderboard). Models trained on targets <= origin only."}
    (OUT / "local_score.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_level_ours"}, indent=2))


if __name__ == "__main__":
    main()
