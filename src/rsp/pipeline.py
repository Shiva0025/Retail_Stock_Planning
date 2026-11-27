"""Training, chronological tuning, policy selection, freezing and the single final evaluation.

Protocol (see IMPLEMENTATION_PLAN.md §3):
  * validation models: training targets <= V-14 (first validation origin); scored on every
    eligible row of the validation window with lag inputs refreshed up to each row's origin.
  * final models: frozen hyperparameters, refit on development targets <= T-14 (first test
    origin); scored once on every eligible test row.
"""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import models as M
from .config import Config, load_json, save_json, update_run_status
from .data import M5Data, load_data
from .features import ALL_FEATURES, FeatureBuilder, fallback_flags, sample_training_pairs, window_days
from .metrics import nsc, summarize, wape
from .policy import q_baseline, q_safety, select_k

log = logging.getLogger("rsp.pipeline")


@dataclass
class FeatureSet:
    series_idx: np.ndarray
    t: np.ndarray
    X: np.ndarray          # float32 [n, len(features)]
    features: list
    y: np.ndarray | None = None

    def subset(self, mask):
        return FeatureSet(self.series_idx[mask], self.t[mask], self.X[mask], self.features,
                          None if self.y is None else self.y[mask])

    def cols(self, feats):
        idx = [self.features.index(f) for f in feats]
        return np.ascontiguousarray(self.X[:, idx])


class Ctx:
    """Holds data + a lazily constructed FeatureBuilder; caches feature matrices as parquet."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.data: M5Data = load_data(cfg)
        self._fb: FeatureBuilder | None = None
        self.feat_dir = cfg.path("artifact_dir") / "features"
        self.feat_dir.mkdir(parents=True, exist_ok=True)

    @property
    def fb(self) -> FeatureBuilder:
        if self._fb is None:
            t0 = time.perf_counter()
            self._fb = FeatureBuilder(self.data, self.cfg.horizon)
            log.info("FeatureBuilder ready in %.1fs", time.perf_counter() - t0)
        return self._fb

    def _spec(self, name):
        sp, cfg = self.data.split, self.cfg
        if name == "train_val":
            return ("pairs", sp["validation"]["fit_target_cutoff_idx"])
        if name == "train_final":
            return ("pairs", sp["test"]["fit_target_cutoff_idx"])
        if name in ("val", "test"):
            return ("window", "validation" if name == "val" else "test")
        raise KeyError(name)

    def release_builder(self):
        """Free the ~1.6 GB of cumulative arrays once features are cached."""
        self._fb = None
        gc.collect()

    def _write_features(self, name: str, path: Path):
        """Build features day by day and stream them to parquet (no big concat in memory)."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        kind, arg = self._spec(name)
        t0 = time.perf_counter()
        if kind == "pairs":
            pairs = sample_training_pairs(self.data, arg, self.cfg.training["window_days"],
                                          self.cfg.training["n_rows"], self.cfg.seed, self.cfg.horizon)
            jobs = [(t, pairs[t]) for t in sorted(pairs)]
        else:
            elig = self.data.eligible_series(arg)
            Y = self.data.Y
            jobs = [(t, np.flatnonzero(elig & ~np.isnan(Y[:, t]))) for t in window_days(self.data, arg)]
        writer, n, hist = None, 0, []
        tmp = path.with_suffix(".tmp")
        try:
            for t, rows in jobs:
                df = self.fb.build_day(int(t), rows)
                tab = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp, tab.schema)
                writer.write_table(tab)
                n += len(df)
                hist.append(df["hist_len"].to_numpy())
        finally:
            if writer is not None:
                writer.close()
        tmp.rename(path)
        save_json(fallback_flags(pd.DataFrame({"hist_len": np.concatenate(hist)})),
                  self.cfg.results / "features" / f"fallback_{name}.json")
        log.info("built features %s: %d rows in %.1fs", name, n, time.perf_counter() - t0)

    def features(self, name: str, with_target: bool = True) -> FeatureSet:
        import pyarrow.parquet as pq
        path = self.feat_dir / f"{name}.parquet"
        if not path.exists():
            self._write_features(name, path)
        pf = pq.ParquetFile(path)
        n = pf.metadata.num_rows
        X = np.empty((n, len(ALL_FEATURES)), np.float32)
        sidx = np.empty(n, np.int32)
        tt = np.empty(n, np.int32)
        pos = 0
        for rg in range(pf.num_row_groups):          # one row group at a time -> small transient memory
            tab = pf.read_row_group(rg)
            m = tab.num_rows
            sidx[pos:pos + m] = tab.column("series_idx").to_numpy()
            tt[pos:pos + m] = tab.column("t").to_numpy()
            for j, c in enumerate(ALL_FEATURES):
                X[pos:pos + m, j] = tab.column(c).to_numpy()
            pos += m
            del tab
        fs = FeatureSet(sidx, tt, X, list(ALL_FEATURES))
        if with_target:
            fs.y = np.asarray(self.data.Y[fs.series_idx, fs.t], dtype=np.float32)
            assert not np.isnan(fs.y).any(), "evaluation/training rows must have observed targets"
        return fs


def _model_params(cfg: Config, name: str, best: dict) -> list[dict]:
    grid = M.expand_grid(cfg.models[name])
    if name == "pca_ridge":
        return [{"alpha": best["ridge"]["alpha"], **g} for g in grid]
    if name == "pca_lightgbm":
        return [{**best["lightgbm"], **g} for g in grid]
    return grid


def fit_predict(name, params, Xtr, ytr, Xev, features, seed):
    model = M.make_model(name, params, features, seed)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    yhat = M.predict(model, Xev)
    pred_s = time.perf_counter() - t0
    return model, yhat, fit_s, pred_s


# --------------------------------------------------------------------------------------
# Stage: tune (development data only)
# --------------------------------------------------------------------------------------
def tune(cfg: Config, only: list[str] | None = None, force: bool = False):
    ctx = Ctx(cfg)
    out = cfg.results / "validation"
    out.mkdir(parents=True, exist_ok=True)
    pred_dir = cfg.preds_out / "val"
    pred_dir.mkdir(parents=True, exist_ok=True)
    tr, va = ctx.features("train_val"), ctx.features("val")
    ctx.release_builder()
    log.info("train_val %s  val %s", tr.X.shape, va.X.shape)
    np.save(pred_dir / "_ids_series.npy", va.series_idx)
    np.save(pred_dir / "_ids_t.npy", va.t)
    np.save(pred_dir / "_y.npy", va.y)
    log_path = out / "tuning_log.csv"
    done = pd.read_csv(log_path) if log_path.exists() and not force else pd.DataFrame()
    best_path = out / "best_params.json"
    best = load_json(best_path) if best_path.exists() and not force else {}

    rows = []
    for b in M.BASELINES:
        yhat = M.baseline_predict(b, va.X, va.features)
        np.save(pred_dir / f"{b}.npy", yhat)
        rows.append({"model": b, "params": "{}", "val_wape": wape(va.y, yhat), "fit_s": 0.0, "predict_s": 0.0})
    order = [m for m in M.ML_MODELS if only is None or m in only]
    for name in order:
        if name in best and (pred_dir / f"{name}.npy").exists() and not force:
            log.info("skip %s (already tuned)", name)
            continue
        best_w, best_p, best_pred = np.inf, None, None
        for params in _model_params(cfg, name, best):
            model, yhat, fit_s, pred_s = fit_predict(name, params, tr.X, tr.y, va.X, tr.features, cfg.seed)
            w = wape(va.y, yhat)
            rec = {"model": name, "params": repr(params), "val_wape": w, "fit_s": fit_s, "predict_s": pred_s,
                   "n_train": len(tr.y), "n_val": len(va.y)}
            info = M.pca_info(model)
            if info:
                rec["pca_n_components"] = info["n_components"]
                rec["pca_explained_var"] = info["cumulative"][-1]
            log.info("%-24s %-90s WAPE=%.4f fit=%.1fs pred=%.1fs", name, rec["params"][:90], w, fit_s, pred_s)
            done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
            done.to_csv(log_path, index=False)
            if w < best_w:
                best_w, best_p, best_pred = w, params, yhat
            del model
            gc.collect()
        best[name] = best_p
        np.save(pred_dir / f"{name}.npy", best_pred)
        save_json(best, best_path)
    # summary table: best config per model
    summ = pd.concat([pd.DataFrame(rows), done], ignore_index=True)
    summ = summ.sort_values("val_wape").groupby("model", as_index=False).first()
    tuning_time = done.groupby("model")["fit_s"].sum().rename("tuning_fit_s_total")
    n_cfg = done.groupby("model").size().rename("n_configs")
    summ = summ.merge(tuning_time, on="model", how="left").merge(n_cfg, on="model", how="left")
    summ["display"] = summ["model"].map(M.DISPLAY)
    summ.sort_values("val_wape").to_csv(out / "validation_summary.csv", index=False)
    _pca_variance_curve(cfg, tr)
    update_run_status(cfg, "tune", "ok", models=list(best))
    return summ


def _pca_variance_curve(cfg, tr: FeatureSet):
    """Explained variance of PCA on the numeric block, fitted on the training rows only."""
    from .features import NUMERIC_FEATURES
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xn = np.log1p(np.clip(tr.cols(NUMERIC_FEATURES), 0, None))
    p = PCA(random_state=cfg.seed).fit(StandardScaler().fit_transform(Xn))
    tab = pd.DataFrame({"component": np.arange(1, len(p.explained_variance_ratio_) + 1),
                        "explained_variance_ratio": p.explained_variance_ratio_,
                        "cumulative": np.cumsum(p.explained_variance_ratio_)})
    tab.to_csv(cfg.results / "validation" / "pca_explained_variance.csv", index=False)
    load = pd.DataFrame(p.components_[:5].T, index=NUMERIC_FEATURES, columns=[f"PC{i}" for i in range(1, 6)])
    load.to_csv(cfg.results / "validation" / "pca_loadings_top5.csv")


# --------------------------------------------------------------------------------------
# Stage: freeze (policy selection on validation + frozen spec)
# --------------------------------------------------------------------------------------
def load_val_predictions(cfg: Config):
    d = cfg.preds_out / "val"
    ids = pd.DataFrame({"series_idx": np.load(d / "_ids_series.npy"), "t": np.load(d / "_ids_t.npy"),
                        "y": np.load(d / "_y.npy")})
    preds = {m: np.load(d / f"{m}.npy") for m in M.BASELINES + M.ML_MODELS if (d / f"{m}.npy").exists()}
    return ids, preds


def freeze(cfg: Config):
    ctx = Ctx(cfg)
    va = ctx.features("val")
    ids, preds = load_val_predictions(cfg)
    assert np.array_equal(ids["series_idx"].to_numpy(), va.series_idx)
    sigma = va.cols(["rstd_28"])[:, 0]
    best = load_json(cfg.results / "validation" / "best_params.json")
    missing = [m for m in M.ML_MODELS if m not in preds]
    if missing:
        raise RuntimeError(f"cannot freeze: models not tuned: {missing}")
    c_u, c_o = cfg.cost["c_u"], cfg.cost["c_o"]
    pol_rows, sens_rows, ks = [], [], {}
    for m, yhat in preds.items():
        k, tab = select_k(va.y, yhat, sigma, cfg.policy["k_grid"], c_u, c_o)
        ks[m] = k
        tab.assign(model=m).to_csv(cfg.results / "validation" / f"policy_k_curve_{m}.csv", index=False)
        pol_rows.append({"model": m, "val_wape": wape(va.y, yhat), "k_selected": k,
                         "val_nsc_baseline_q=yhat": nsc(va.y, yhat, c_u, c_o),
                         "val_nsc_policy": nsc(va.y, q_safety(yhat, sigma, k), c_u, c_o)})
        for r in cfg.cost["sensitivity_ratios"]:
            kr, _ = select_k(va.y, yhat, sigma, cfg.policy["k_grid"], float(r), 1.0)
            sens_rows.append({"model": m, "c_u_over_c_o": r, "k_selected_on_val": kr})
    pol = pd.DataFrame(pol_rows).sort_values("val_wape")
    pol.to_csv(cfg.results / "validation" / "policy_selection.csv", index=False)
    sens = pd.DataFrame(sens_rows)
    preferred = pol[pol["model"].isin(M.ML_MODELS)].iloc[0]["model"]
    sp = ctx.data.split
    spec = {
        "frozen": True, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "run_name": cfg.run_name,
        "selection_rule": "lowest pooled validation WAPE among ML models (baselines reported for reference)",
        "preferred_model": preferred, "features": ALL_FEATURES, "best_params": best,
        "policy": {"type": "q = max(0, y_hat + k * rstd_28)", "k_by_model": ks, "cost": cfg.cost,
                   "k_by_ratio": {m: dict(zip(g["c_u_over_c_o"].astype(str), g["k_selected_on_val"]))
                                  for m, g in sens.groupby("model")}},
        "training": {"window_days": cfg.training["window_days"], "n_rows": cfg.training["n_rows"],
                     "final_fit_target_cutoff": sp["test"]["fit_target_cutoff_date"],
                     "validation_fit_target_cutoff": sp["validation"]["fit_target_cutoff_date"]},
        "seed": cfg.seed, "horizon": cfg.horizon, "split": {k: sp[k] for k in ("D", "n_test", "validation", "test")},
        "data_sha256": load_json(cfg.results / "data_validation.json")["data_files_sha256"],
        "analysis_settings": {"ablation": cfg.ablation, "efficiency": cfg.efficiency},
    }
    save_json(spec, cfg.results / "frozen_spec.json")
    update_run_status(cfg, "freeze", "ok", preferred_model=preferred)
    log.info("FROZEN. preferred model = %s", preferred)
    return spec


# --------------------------------------------------------------------------------------
# Stage: final (single evaluation on the test window)
# --------------------------------------------------------------------------------------
def final(cfg: Config, force: bool = False):
    spec_p = cfg.results / "frozen_spec.json"
    if not spec_p.exists():
        raise RuntimeError("no frozen_spec.json — run `freeze` first; the test window is only used after freezing")
    out = cfg.results / "final"
    if (out / "test_metrics.csv").exists() and not force:
        raise RuntimeError("final evaluation already exists; refusing to re-run on the test window (use --force "
                           "only to reproduce, never to tune)")
    out.mkdir(parents=True, exist_ok=True)
    spec = load_json(spec_p)
    ctx = Ctx(cfg)
    data = ctx.data
    # Task §2 asks for y_hat and q for EVERY series; the hold-out rule (§4.4) evaluates only series with a
    # development observation. Excluded series (launched inside the test window) are therefore predicted
    # too, flagged evaluated=False, and never enter any metric.
    excl = ~data.eligible_series("test")
    ex = ctx.fb.build(days=window_days(data, "test"), rows_mask=excl) if excl.any() else None
    ctx.release_builder()
    ex_X = None if ex is None or ex.empty else np.ascontiguousarray(ex[ALL_FEATURES].to_numpy(np.float32))
    tr = ctx.features("train_final")
    te = ctx.features("test")                      # targets are read here for the first time
    ctx.release_builder()
    mdir = cfg.models_out / "final"
    mdir.mkdir(parents=True, exist_ok=True)
    pdir = cfg.preds_out / "test"
    wdir = cfg.preds_out / "test_wide"
    pdir.mkdir(parents=True, exist_ok=True)
    wdir.mkdir(parents=True, exist_ok=True)
    sigma = te.cols(["rstd_28"])[:, 0]
    c_u, c_o = cfg.cost["c_u"], cfg.cost["c_o"]
    t0_idx = data.split["test"]["start_idx"]
    n_test = data.split["test"]["n_days"]
    np.save(wdir / "_y.npy", _to_wide(data.S, n_test, te.series_idx, te.t - t0_idx, te.y))
    id_frame = _id_frame(data, te.series_idx, te.t, cfg.horizon)
    if ex_X is not None:
        ex_ids = _id_frame(data, ex["series_idx"].to_numpy(), ex["t"].to_numpy(), cfg.horizon)
        ex_sigma = ex["rstd_28"].to_numpy()
        ex_y = np.asarray(data.Y[ex["series_idx"].to_numpy(), ex["t"].to_numpy()], np.float32)
    rows = []
    for name in M.BASELINES + M.ML_MODELS:
        if name in M.BASELINES:
            model, fit_s, size = None, 0.0, 0
            t0 = time.perf_counter()
            yhat = M.baseline_predict(name, te.X, te.features)
            pred_s = time.perf_counter() - t0
        else:
            model, yhat, fit_s, pred_s = fit_predict(name, spec["best_params"][name], tr.X, tr.y, te.X,
                                                     tr.features, cfg.seed)
            mp = mdir / f"{name}.joblib"
            joblib.dump(model, mp)
            size = mp.stat().st_size
        k = spec["policy"]["k_by_model"][name]
        q_pol = q_safety(yhat, sigma, k)
        q_base = q_baseline(yhat)
        assert np.array_equal(q_base, yhat), "baseline policy must be exactly q = y_hat"
        met = summarize(te.y, yhat, q_pol, c_u, c_o)
        met.update({"model": name, "display": M.DISPLAY[name], "k_policy": k, "final_fit_s": fit_s,
                    "test_predict_s": pred_s, "model_size_bytes": size, "n_train_rows": len(tr.y),
                    "n_features": len(tr.features), "threads": M.THREADS.get(name, 1)})
        # cost-ratio sensitivity: k chosen on validation for each ratio, applied once here
        for r, kr in spec["policy"]["k_by_ratio"][name].items():
            met[f"nsc_ratio{r}_baseline"] = nsc(te.y, yhat, float(r), 1.0)
            met[f"nsc_ratio{r}_policy"] = nsc(te.y, q_safety(yhat, sigma, kr), float(r), 1.0)
        rows.append(met)
        log.info("TEST %-26s WAPE=%.4f  NSC base=%.4f policy=%.4f", name, met["wape"],
                 met["nsc_baseline"], met["nsc_policy"])
        pred = id_frame.copy()
        pred["model"] = name
        pred["y_hat"] = yhat
        pred["q_baseline"] = q_base
        pred["q_policy"] = q_pol
        pred["y"] = te.y
        pred["evaluated"] = True
        W_y = _to_wide(data.S, n_test, te.series_idx, te.t - t0_idx, yhat)
        W_q = _to_wide(data.S, n_test, te.series_idx, te.t - t0_idx, q_pol)
        if ex_X is not None:
            ex_yhat = M.baseline_predict(name, ex_X, ALL_FEATURES) if model is None else M.predict(model, ex_X)
            ex_q = q_safety(ex_yhat, ex_sigma, k)
            exf = ex_ids.copy()
            exf["model"] = name
            exf["y_hat"] = ex_yhat
            exf["q_baseline"] = q_baseline(ex_yhat)
            exf["q_policy"] = ex_q
            exf["y"] = ex_y
            exf["evaluated"] = False
            pred = pd.concat([pred, exf], ignore_index=True)
            W_y[ex["series_idx"].to_numpy(), ex["t"].to_numpy() - t0_idx] = ex_yhat
            W_q[ex["series_idx"].to_numpy(), ex["t"].to_numpy() - t0_idx] = ex_q
        pred.to_parquet(pdir / f"{name}.parquet", index=False)
        np.save(wdir / f"{name}_yhat.npy", W_y)
        np.save(wdir / f"{name}_qpolicy.npy", W_q)
        del model
        gc.collect()
    met = pd.DataFrame(rows).sort_values("wape")
    met.to_csv(out / "test_metrics.csv", index=False)
    save_json({"n_eval_rows": len(te.y), "n_eval_series": int(len(np.unique(te.series_idx))),
               "excluded_series": data.split["test_excluded_series"], "excluded_series_list": data.split["excluded_test_series"], "fallback": fallback_flags(
                   pd.DataFrame({"hist_len": te.cols(["hist_len"])[:, 0]})),
               "expected_eligible_rows": data.split["test_eligible_rows"],
               "excluded_series_rows_predicted_not_evaluated": 0 if ex_X is None else int(len(ex_X))},
              out / "coverage.json")
    assert len(te.y) == data.split["test_eligible_rows"], "test coverage mismatch"
    n_rows = len(te.y)
    update_run_status(cfg, "final_test_evaluation", "ok", n_rows=n_rows)
    del tr, te, id_frame, sigma, ex, ex_X
    gc.collect()                                   # free ~1.5 GB before rebuilding the feature builder
    future_forecasts(cfg, ctx, spec, mdir)
    update_run_status(cfg, "final", "ok", n_rows=n_rows)
    return met


def _to_wide(S, n_days, s_idx, day_off, values):
    W = np.full((S, n_days), np.nan, np.float32)
    W[s_idx, day_off] = values
    return W


def _id_frame(data: M5Data, s_idx, t, h) -> pd.DataFrame:
    meta = data.meta
    dates = pd.to_datetime(data.calendar["date"]).to_numpy()
    df = pd.DataFrame({
        "series_id": pd.Categorical(meta["id"].to_numpy()[s_idx]),
        "item_id": pd.Categorical(meta["item_id"].to_numpy()[s_idx]),
        "store_id": pd.Categorical(meta["store_id"].to_numpy()[s_idx]),
        "dept_id": pd.Categorical(meta["dept_id"].to_numpy()[s_idx]),
        "cat_id": pd.Categorical(meta["cat_id"].to_numpy()[s_idx]),
        "state_id": pd.Categorical(meta["state_id"].to_numpy()[s_idx]),
        "target_date": dates[t], "forecast_origin": dates[t - h],
    })
    return df


def run_future(cfg: Config):
    """Stand-alone stage: future forecasts with the saved final models (never touches test targets)."""
    spec = load_json(cfg.results / "frozen_spec.json")
    future_forecasts(cfg, Ctx(cfg), spec, cfg.models_out / "final")
    update_run_status(cfg, "future", "ok")


def future_forecasts(cfg: Config, ctx: Ctx, spec: dict, mdir: Path):
    """Genuine forecasts for the h days after the last observed date (no actuals exist)."""
    data = ctx.data
    fut = data.split["future"]
    days = list(range(fut["start_idx"], fut["end_idx"] + 1))
    elig = (~np.isnan(np.asarray(data.Y))).any(1)
    df = ctx.fb.build(days=days, rows_mask=elig)
    ctx.release_builder()
    X = np.ascontiguousarray(df[ALL_FEATURES].to_numpy(np.float32))
    sigma = df["rstd_28"].to_numpy()
    ids = _id_frame(data, df["series_idx"].to_numpy(), df["t"].to_numpy(), cfg.horizon)
    fdir = cfg.preds_out / "future"
    fdir.mkdir(parents=True, exist_ok=True)
    for name in M.BASELINES + M.ML_MODELS:
        yhat = M.baseline_predict(name, X, ALL_FEATURES) if name in M.BASELINES else \
            M.predict(joblib.load(mdir / f"{name}.joblib"), X)
        f = ids.copy()
        f["model"] = name
        f["y_hat"] = yhat
        f["q_baseline"] = yhat
        f["q_policy"] = q_safety(yhat, sigma, spec["policy"]["k_by_model"][name])
        f["mode"] = "genuine future forecast (no actual available)"
        f.to_parquet(fdir / f"{name}.parquet", index=False)
    log.info("future forecasts written for %d series x %d days", int(elig.sum()), len(days))
