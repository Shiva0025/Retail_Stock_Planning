"""Analysis C — Model efficiency.

Questions: what does each model cost to train / run / store, and is the extra cost repaid
in accuracy?

  run_scaling (validation, before freezing):
      fit every ML model (validation-selected params) on nested seeded training subsets of
      increasing size (up to several million rows, drawn from a larger seeded pool with the same
      validation cutoff); every fit runs in a FRESH process (memprobe) that reports fit time and the
      kernel's peak-RSS high-water mark, so memory is measured reliably. Validation WAPE is computed
      on the same seeded evaluation subset used by the ablation. A fit is skipped (and recorded as
      skipped, with the reason) only if its memory, projected from the previous size, would exceed
      the configured laptop budget.
  run_efficiency (after the final run):
      for every saved FINAL model: on-disk size, a complexity count (nodes/leaves/coefs), and
      inference time measured `inference_repeats` times on the same fixed rows (median and
      min/max reported); joined with tuning time (sum of grid fits), final fit time and
      validation / test WAPE.

Timing procedure: time.perf_counter wall clock, one process, no other pipeline stage running,
thread counts as listed in models.THREADS (sklearn DT/AdaBoost/GBR are single-threaded by design).
"""
from __future__ import annotations

import gc
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd

from .. import models as M
from ..config import Config, hardware_info, load_json, save_json, update_run_status
from ..metrics import wape
from ..pipeline import Ctx
from .ablation import analysis_subsets

log = logging.getLogger("rsp.efficiency")


def _pool(ctx: Ctx, cfg: Config):
    """Seeded training pool for the scaling study: same cutoff/window/seed rule as the main sample."""
    from ..features import ALL_FEATURES, sample_training_pairs
    from ..pipeline import FeatureSet
    path = ctx.feat_dir / "train_val_scaling_pool.parquet"
    n_pool = int(cfg.efficiency["pool_rows"])
    if not path.exists():
        pairs = sample_training_pairs(ctx.data, ctx.data.split["validation"]["fit_target_cutoff_idx"],
                                      cfg.training["window_days"], n_pool, cfg.seed + 3, cfg.horizon)
        import pyarrow as pa
        import pyarrow.parquet as pq
        writer = None
        for t in sorted(pairs):
            tab = pa.Table.from_pandas(ctx.fb.build_day(int(t), pairs[t]), preserve_index=False)
            writer = writer or pq.ParquetWriter(path, tab.schema)
            writer.write_table(tab)
        writer.close()
        ctx.release_builder()
    df = pd.read_parquet(path)
    X = np.ascontiguousarray(df[ALL_FEATURES].to_numpy(np.float32))
    fs = FeatureSet(df["series_idx"].to_numpy(np.int32), df["t"].to_numpy(np.int32), X, list(ALL_FEATURES))
    del df
    fs.y = np.asarray(ctx.data.Y[fs.series_idx, fs.t], dtype=np.float32)
    return fs


def _rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


def _cgroup_cap_mb() -> float | None:
    """Hard memory limit of this process's cgroup (set by scripts/run_capped.sh), if any."""
    try:
        rel = open("/proc/self/cgroup").read().strip().split("::")[-1]
        v = open(f"/sys/fs/cgroup{rel}/memory.max").read().strip()
        return None if v == "max" else int(v) / 2**20
    except Exception:
        return None


def _release_arrow():
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def run_scaling(cfg: Config, force: bool = False):
    import json
    import subprocess
    import sys
    out = cfg.results / "analysis" / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    res_p = out / "scaling_results.csv"
    done = pd.read_csv(res_p) if res_p.exists() and not force else pd.DataFrame(columns=["model", "n_train"])
    best = load_json(cfg.results / "validation" / "best_params.json")
    ctx = Ctx(cfg)
    va = ctx.features("val")
    _, ev_mask = analysis_subsets(cfg, None, va, cfg.ablation["n_rows"], cfg.ablation["eval_series"])
    Xev, yev = np.ascontiguousarray(va.X[ev_mask]), va.y[ev_mask]
    del va
    gc.collect()
    pool = _pool(ctx, cfg)
    perm = np.random.default_rng(cfg.seed + 4).permutation(len(pool.y))     # nested subsets
    sizes = sorted(n for n in set(cfg.efficiency["train_sizes"]) if n <= len(pool.y))
    budget = float(cfg.efficiency["memory_budget_mb"])
    tmp = cfg.path("artifact_dir") / "tmp_scaling"
    tmp.mkdir(parents=True, exist_ok=True)
    last: dict[str, tuple[int, float]] = {}
    for _, r in done.iterrows():
        if pd.notna(r.get("fit_peak_mb")):
            last[r["model"]] = (int(r["n_train"]), float(r["fit_peak_mb"]))
    # Write every nested subset to disk first, then free the pool and the data arrays so the parent stays small
    # while the child processes fit (the first v2 attempt was OOM-killed at 3M rows because the parent held ~2.9 GB).
    for n in sizes:
        if not (tmp / f"X_{n}.npy").exists():
            idx = perm[:n]
            np.save(tmp / f"X_{n}.npy", np.ascontiguousarray(pool.X[idx]))
            np.save(tmp / f"y_{n}.npy", pool.y[idx])
    del pool, perm
    ctx.release_builder()
    ctx.data = None
    _release_arrow()
    gc.collect()
    cap = _cgroup_cap_mb()
    for n in sizes:
        xp, yp = tmp / f"X_{n}.npy", tmp / f"y_{n}.npy"
        for name in M.ML_MODELS:
            if ((done["model"] == name) & (done["n_train"] == n)).any():
                continue
            rec = {"model": name, "n_train": n, "threads": M.THREADS[name]}
            if name in last:
                n0, m0 = last[name]
                projected = m0 * n / n0 + n * 38 * 4 / 2**20
                parent = _rss_mb()
                if projected > budget or (cap and parent + projected > 0.9 * cap):
                    why = (f"projected fit memory {projected:,.0f} MB > laptop budget {budget:,.0f} MB"
                           if projected > budget else
                           f"projected fit memory {projected:,.0f} MB + parent {parent:,.0f} MB > 90% of cap {cap:,.0f} MB")
                    rec.update({"status": "skipped", "reason": f"{why} (from {m0:,.0f} MB at {n0:,} rows)"})
                    log.info("scaling n=%-8d %-22s SKIPPED (%s)", n, name, rec["reason"])
                    done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
                    done.to_csv(res_p, index=False)
                    continue
            mp = tmp / f"{name}.joblib"
            proc = subprocess.run([sys.executable, "-m", "rsp.analysis.memprobe", str(xp), str(yp),
                                   name, json.dumps(best[name]), str(cfg.seed), str(mp)],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                rec.update({"status": "failed", "reason": (proc.stderr.strip().splitlines() or ["killed"])[-1][:200]})
                log.warning("scaling n=%-8d %-22s FAILED: %s", n, name, rec["reason"])
            else:
                probe = json.loads(proc.stdout.strip().splitlines()[-1])
                model = joblib.load(mp)
                yhat = M.predict(model, Xev)
                rec.update({"status": "ok", "fit_s": probe["fit_s"], "fit_peak_mb": probe["fit_peak_mb"],
                            "model_size_mb": mp.stat().st_size / 2**20, "val_wape_subset": wape(yev, yhat)})
                last[name] = (n, probe["fit_peak_mb"])
                log.info("scaling n=%-8d %-22s fit=%7.1fs peak+%6.0fMB WAPE=%.4f", n, name, probe["fit_s"],
                         probe["fit_peak_mb"], rec["val_wape_subset"])
                del model
                mp.unlink(missing_ok=True)
            done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
            done.to_csv(res_p, index=False)
            gc.collect()
    for f in tmp.glob("*"):
        f.unlink()
    update_run_status(cfg, "efficiency_scaling", "ok", sizes=sizes)
    return done


def complexity(name, model) -> dict:
    """Best-effort structural size of a fitted model."""
    try:
        reg = model.named_steps["reg"] if hasattr(model, "named_steps") else model
        if name == "decision_tree":
            return {"n_trees": 1, "total_nodes": int(reg.tree_.node_count)}
        if name in ("random_forest", "adaboost"):
            return {"n_trees": len(reg.estimators_), "total_nodes": int(sum(e.tree_.node_count for e in reg.estimators_))}
        if name == "gradient_boosting":
            return {"n_trees": int(reg.estimators_.size),
                    "total_nodes": int(sum(e.tree_.node_count for e in reg.estimators_.ravel()))}
        if name == "xgboost":
            dump = reg.get_booster().get_dump()
            return {"n_trees": len(dump), "total_nodes": int(sum(d.count("\n") for d in dump))}
        if name in ("lightgbm", "pca_lightgbm"):
            info = reg.booster_.dump_model()["tree_info"]
            return {"n_trees": len(info), "total_nodes": int(sum(2 * t["num_leaves"] - 1 for t in info))}
        if name in ("ridge", "pca_ridge"):
            return {"n_trees": 0, "total_nodes": 0, "n_coefficients": int(np.size(reg.coef_)) + 1}
    except Exception as e:  # pragma: no cover
        log.warning("complexity(%s) failed: %r", name, e)
    return {}


def run_efficiency(cfg: Config):
    out = cfg.results / "analysis" / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(cfg)
    va = ctx.features("val", with_target=False)
    rng = np.random.default_rng(cfg.seed + 2)
    rows = np.sort(rng.choice(len(va.series_idx), size=min(cfg.efficiency["inference_rows"], len(va.series_idx)),
                              replace=False))
    X = np.ascontiguousarray(va.X[rows])
    reps = int(cfg.efficiency["inference_repeats"])
    tune_log = pd.read_csv(cfg.results / "validation" / "tuning_log.csv")
    val_summary = pd.read_csv(cfg.results / "validation" / "validation_summary.csv").set_index("model")
    test = pd.read_csv(cfg.results / "final" / "test_metrics.csv").set_index("model")
    recs = []
    for name in M.ML_MODELS:
        path = cfg.models_out / "final" / f"{name}.joblib"
        if not path.exists():
            log.warning("missing final model %s", path)
            continue
        t0 = time.perf_counter()
        model = joblib.load(path)
        load_s = time.perf_counter() - t0
        M.predict(model, X[:1000])                    # warm-up (not timed)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            M.predict(model, X)
            times.append(time.perf_counter() - t0)
        times = np.array(times)
        tl = tune_log[tune_log["model"] == name]
        rec = {"model": name, "display": M.DISPLAY[name], "threads": M.THREADS[name],
               "model_size_mb": path.stat().st_size / 2**20, "load_s": load_s,
               "tuning_fit_s_total": float(tl["fit_s"].sum()), "n_tuning_configs": int(len(tl)),
               "final_fit_s": float(test.loc[name, "final_fit_s"]),
               "infer_s_per_100k_median": float(np.median(times)) / len(X) * 1e5,
               "infer_s_per_100k_min": float(times.min()) / len(X) * 1e5,
               "infer_s_per_100k_max": float(times.max()) / len(X) * 1e5,
               "val_wape": float(val_summary.loc[name, "val_wape"]), "test_wape": float(test.loc[name, "wape"]),
               **complexity(name, model)}
        recs.append(rec)
        log.info("efficiency %-24s size=%.1fMB infer=%.3fs/100k", name, rec["model_size_mb"], rec["infer_s_per_100k_median"])
        del model
        gc.collect()
    for b in M.BASELINES:
        recs.append({"model": b, "display": M.DISPLAY[b], "threads": 1, "model_size_mb": 0.0, "tuning_fit_s_total": 0.0,
                     "n_tuning_configs": 0, "final_fit_s": 0.0, "infer_s_per_100k_median": 0.0,
                     "val_wape": float(val_summary.loc[b, "val_wape"]), "test_wape": float(test.loc[b, "wape"])})
    tab = pd.DataFrame(recs)
    sc_p = cfg.results / "analysis" / "efficiency" / "scaling_results.csv"
    if sc_p.exists():                       # reliable fresh-process peak memory at the main training size
        sc = pd.read_csv(sc_p)
        sc = sc[(sc["n_train"] == cfg.training["n_rows"]) & (sc.get("status", "ok") == "ok")]
        tab = tab.merge(sc[["model", "fit_peak_mb"]].rename(columns={"fit_peak_mb": "fit_peak_mb_at_main_size"}),
                        on="model", how="left")
    tab.to_csv(out / "efficiency_table.csv", index=False)
    save_json({"hardware": hardware_info(), "inference_rows": len(X), "inference_repeats": reps,
               "timing": "time.perf_counter wall clock; warm-up call excluded; median of repeats",
               "tuning_vs_final": "tuning_fit_s_total = sum of fit times over the validation grid (300k-row "
                                  "training sample); final_fit_s = single refit with frozen params"},
              out / "efficiency_setup.json")
    _plots(cfg, tab)
    update_run_status(cfg, "efficiency", "ok")
    return tab


def _plots(cfg, tab):
    from ..plotting import FAMILY, family_legend, family_of, plt, save
    ml = tab[~tab["model"].str.startswith("baseline")]
    good = ml[ml["val_wape"] < 1.0]                 # off-scale models are annotated, not plotted
    off = ml[ml["val_wape"] >= 1.0]
    ymax = max(good["val_wape"].max() * 100 + 2.5, 85)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, lab in [(axes[0], "final_fit_s", "final fit time (s, log)"),
                         (axes[1], "infer_s_per_100k_median", "inference time per 100k rows (s, log)")]:
        d = good.sort_values("val_wape").reset_index(drop=True)
        for i, r in d.iterrows():
            ax.scatter(r[col], r["val_wape"] * 100, s=30 + 6 * np.sqrt(r["model_size_mb"]),
                       color=FAMILY[family_of(r["model"])], edgecolor="white", linewidth=1.5, zorder=3)
            dy = 7 if i % 2 == 0 else -11
            # labels to the LEFT for models that sit next to a near-identical neighbour
            left = r["model"] in ("lightgbm", "xgboost", "decision_tree", "ridge")
            ax.annotate(r["display"], (r[col], r["val_wape"] * 100), fontsize=7, xytext=(-6 if left else 6, dy),
                        textcoords="offset points", color="#52514e", ha="right" if left else "left")
        for _, r in off.iterrows():
            ax.annotate(f"{r['display']}: {r['val_wape'] * 100:.0f}% (off scale) ↑", (r[col], ymax - 0.3),
                        fontsize=7, ha="center", va="top", color="#52514e")
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("validation WAPE (%)")
        ax.set_ylim(good["val_wape"].min() * 100 - 1.5, ymax)
    for b in tab[tab["model"].str.startswith("baseline")].itertuples():
        for ax in axes:
            if b.val_wape * 100 < ymax:
                ax.axhline(b.val_wape * 100, color="#9a9890", ls=":", lw=0.9)
                ax.annotate(b.display, (ax.get_xlim()[0], b.val_wape * 100), fontsize=6.5, xytext=(3, 2),
                            textcoords="offset points", color="#9a9890")
    axes[0].set_title("Accuracy vs training cost (bubble area ~ model size)")
    axes[1].set_title("Accuracy vs inference cost")
    family_legend(axes[0], ("tree", "boosting", "linear", "pca"), outside=True)
    save(fig, cfg.figures / "efficiency_tradeoff.png")

    sc_p = cfg.results / "analysis" / "efficiency" / "scaling_results.csv"
    if sc_p.exists():
        sc = pd.read_csv(sc_p)
        if "status" in sc.columns:
            sc = sc[sc["status"] == "ok"]
        from ..plotting import SERIES
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        models = [m for m in M.ML_MODELS if m in set(sc["model"])]
        off = [m for m in models if sc.loc[sc["model"] == m, "val_wape_subset"].max() > 1.0]   # >100% WAPE
        for i, m in enumerate(models):
            d = sc[sc["model"] == m].sort_values("n_train")
            st = "-" if i < 8 else "--"
            c = SERIES[i % 8]
            axes[0].plot(d["n_train"], d["fit_s"], marker="o", ms=4, ls=st, color=c, label=M.DISPLAY[m])
            if "fit_peak_mb" in d:
                axes[2].plot(d["n_train"], d["fit_peak_mb"], marker="o", ms=4, ls=st, color=c)
            if m not in off:
                axes[1].plot(d["n_train"], d["val_wape_subset"] * 100, marker="o", ms=4, ls=st, color=c)
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel("training rows (log)")
        axes[0].set_yscale("log")
        axes[2].set_yscale("log")
        axes[0].set_ylabel("fit time (s, log)")
        axes[1].set_ylabel("validation WAPE on analysis subset (%)")
        axes[2].set_ylabel("peak memory of the fit (MB, log)")
        axes[0].set_title("Training time vs training-set size")
        axes[1].set_title("Accuracy vs size" + (f" ({', '.join(M.DISPLAY[m] for m in off)} >100%, omitted)" if off else ""))
        axes[2].set_title("Fit memory vs size (fresh-process peak RSS)")
        axes[0].legend(ncol=2, fontsize=7)
        save(fig, cfg.figures / "efficiency_scaling.png")
