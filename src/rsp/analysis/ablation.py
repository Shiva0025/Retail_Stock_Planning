"""Analysis A — Feature analysis & ablation (validation window only).

Question: how much does each feature group contribute, and is it consistent across models?
Experiment: for every ML model (validation-selected hyperparameters) train on the same seeded
training sample with (a) all features, (b) one group removed at a time, (c) an autoregressive-only
set (lags + rolling). Score pooled WAPE on all validation rows of a fixed seeded subset of
series. Delta = WAPE(variant) - WAPE(full); positive delta => the removed group helped.
"""
from __future__ import annotations

import gc
import logging
import time

import numpy as np
import pandas as pd

from .. import models as M
from ..config import Config, load_json, update_run_status
from ..features import ALL_FEATURES, FEATURE_GROUPS, NUMERIC_FEATURES
from ..metrics import wape
from ..pipeline import Ctx

log = logging.getLogger("rsp.ablation")


def feature_sets() -> dict[str, list[str]]:
    sets = {"full": list(ALL_FEATURES)}
    for g, cols in FEATURE_GROUPS.items():
        sets[f"minus_{g}"] = [f for f in ALL_FEATURES if f not in cols]
    sets["only_lags_rolling"] = FEATURE_GROUPS["lags"] + FEATURE_GROUPS["rolling"]
    return sets


def analysis_subsets(cfg: Config, tr, va, n_rows: int, n_series: int):
    """Seeded subsets shared by ablation and the efficiency scaling study (chosen without outcomes).

    Independent generators: the evaluation series depend only on (seed, the validation series), so
    every analysis scores exactly the same rows regardless of training-set size."""
    tr_idx = np.random.default_rng(cfg.seed + 2).permutation(len(tr.y)) if tr is not None else None
    ser = np.unique(va.series_idx)
    pick = np.random.default_rng(cfg.seed + 1).choice(ser, size=min(n_series, len(ser)), replace=False)
    ev_mask = np.isin(va.series_idx, pick)
    return tr_idx, ev_mask


def adapt_params(name, params, feats):
    p = dict(params)
    if name in M.PCA_MODELS and p.get("n_components") is not None:
        n_num = len([f for f in feats if f in NUMERIC_FEATURES])
        p["n_components"] = min(p["n_components"], n_num)
    return p


def run_ablation(cfg: Config, force: bool = False):
    out = cfg.results / "analysis" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    res_p = out / "ablation_results.csv"
    done = pd.read_csv(res_p) if res_p.exists() and not force else pd.DataFrame(columns=["model", "feature_set"])
    best = load_json(cfg.results / "validation" / "best_params.json")
    ctx = Ctx(cfg)
    tr, va = ctx.features("train_val"), ctx.features("val")
    tr_idx, ev_mask = analysis_subsets(cfg, tr, va, cfg.ablation["n_rows"], cfg.ablation["eval_series"])
    trs = tr_idx[: cfg.ablation["n_rows"]]
    Xtr_all, ytr = tr.X[trs], tr.y[trs]
    Xev_all, yev = va.X[ev_mask], va.y[ev_mask]
    log.info("ablation: %d training rows, %d evaluation rows", len(ytr), len(yev))
    sets = feature_sets()
    for fs_name, feats in sets.items():
        cols = [ALL_FEATURES.index(f) for f in feats]
        Xtr, Xev = np.ascontiguousarray(Xtr_all[:, cols]), np.ascontiguousarray(Xev_all[:, cols])
        for name in M.ML_MODELS:
            if ((done["model"] == name) & (done["feature_set"] == fs_name)).any():
                continue
            params = adapt_params(name, best[name], feats)
            model = M.make_model(name, params, feats, cfg.seed)
            t0 = time.perf_counter()
            model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            yhat = M.predict(model, Xev)
            rec = {"model": name, "feature_set": fs_name, "n_features": len(feats), "wape": wape(yev, yhat),
                   "fit_s": fit_s, "n_train": len(ytr), "n_eval": len(yev)}
            log.info("ablation %-22s %-24s WAPE=%.4f (%.1fs)", fs_name, name, rec["wape"], fit_s)
            done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
            done.to_csv(res_p, index=False)
            del model
            gc.collect()
        # baselines do not depend on feature sets except through lag_14 / rmean_28
    full = done[done["feature_set"] == "full"].set_index("model")["wape"]
    done["delta_vs_full"] = done["wape"] - done["model"].map(full)
    done.to_csv(res_p, index=False)
    piv = done.pivot(index="feature_set", columns="model", values="delta_vs_full")
    piv = piv.reindex(list(sets)).reindex(columns=[m for m in M.ML_MODELS if m in piv.columns])
    piv.to_csv(out / "ablation_delta_pivot.csv")
    done.pivot(index="feature_set", columns="model", values="wape").to_csv(out / "ablation_wape_pivot.csv")
    _plot(cfg, piv)
    update_run_status(cfg, "ablation", "ok", n_runs=len(done))
    return done


def _plot(cfg, piv: pd.DataFrame):
    from ..plotting import DIV, plt, save
    p = piv.drop(index="full", errors="ignore") * 100
    fig, ax = plt.subplots(figsize=(11, 4.4))
    lim = np.nanpercentile(np.abs(p.to_numpy()), 95) or 1
    im = ax.imshow(p.to_numpy(), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(p.shape[1]), [M.DISPLAY[c] for c in p.columns], rotation=35, ha="right")
    ax.set_yticks(range(p.shape[0]), p.index)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * lim else "#0b0b0b")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Δ WAPE vs full feature set (percentage points)")
    ax.set_title("Ablation: change in validation WAPE when a feature group is removed (red = group helped)")
    save(fig, cfg.figures / "ablation_heatmap.png")
