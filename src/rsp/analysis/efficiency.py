"""Analysis C — Model efficiency.

Questions: what does each model cost to train / run / store, and is the extra cost repaid
in accuracy?

  run_scaling (validation, before freezing):
      fit every ML model (validation-selected params) on seeded training subsets of increasing
      size; record wall-clock fit time, peak resident-memory increase during fit, and validation
      WAPE on the same seeded evaluation subset used by the ablation.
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
import threading
import time

import joblib
import numpy as np
import pandas as pd
import psutil

from .. import models as M
from ..config import Config, hardware_info, load_json, save_json, update_run_status
from ..metrics import wape
from ..pipeline import Ctx
from .ablation import analysis_subsets

log = logging.getLogger("rsp.efficiency")


class PeakRSS:
    """Samples this process' RSS every 20 ms; reports the peak increase over the start value."""

    def __enter__(self):
        self.p = psutil.Process(os.getpid())
        self.start = self.peak = self.p.memory_info().rss
        self._stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.02)

    def __exit__(self, *a):
        self._stop = True
        self.th.join()
        self.delta_mb = (self.peak - self.start) / 2**20


def run_scaling(cfg: Config, force: bool = False):
    out = cfg.results / "analysis" / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    res_p = out / "scaling_results.csv"
    done = pd.read_csv(res_p) if res_p.exists() and not force else pd.DataFrame(columns=["model", "n_train"])
    best = load_json(cfg.results / "validation" / "best_params.json")
    ctx = Ctx(cfg)
    tr, va = ctx.features("train_val"), ctx.features("val")
    tr_idx, ev_mask = analysis_subsets(cfg, tr, va, cfg.ablation["n_rows"], cfg.ablation["eval_series"])
    Xev, yev = va.X[ev_mask], va.y[ev_mask]
    sizes = sorted(set(list(cfg.efficiency["train_sizes"]) + [len(tr.y)]))
    for n in sizes:
        idx = tr_idx[:n]
        Xtr, ytr = np.ascontiguousarray(tr.X[idx]), tr.y[idx]
        for name in M.ML_MODELS:
            if ((done["model"] == name) & (done["n_train"] == n)).any():
                continue
            model = M.make_model(name, best[name], tr.features, cfg.seed)
            gc.collect()
            with PeakRSS() as mem:
                t0 = time.perf_counter()
                model.fit(Xtr, ytr)
                fit_s = time.perf_counter() - t0
            yhat = M.predict(model, Xev)
            rec = {"model": name, "n_train": n, "fit_s": fit_s, "fit_peak_rss_increase_mb": mem.delta_mb,
                   "val_wape_subset": wape(yev, yhat), "threads": M.THREADS[name]}
            log.info("scaling n=%-7d %-24s fit=%.1fs mem+%.0fMB WAPE=%.4f", n, name, fit_s, mem.delta_mb,
                     rec["val_wape_subset"])
            done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
            done.to_csv(res_p, index=False)
            del model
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
        if name == "hist_gradient_boosting":
            preds = [p for it in reg._predictors for p in it]
            return {"n_trees": len(preds), "total_nodes": int(sum(len(p.nodes) for p in preds))}
        if name == "xgboost":
            dump = reg.get_booster().get_dump()
            return {"n_trees": len(dump), "total_nodes": int(sum(d.count("\n") for d in dump))}
        if name in ("lightgbm", "pca_lightgbm"):
            info = reg.booster_.dump_model()["tree_info"]
            return {"n_trees": len(info), "total_nodes": int(sum(2 * t["num_leaves"] - 1 for t in info))}
        if name == "catboost":
            return {"n_trees": int(reg.tree_count_), "total_nodes": int(reg.tree_count_ * (2 ** (reg.get_params()["depth"] + 1) - 1))}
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
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        models = [m for m in M.ML_MODELS if m in set(sc["model"])]
        for i, m in enumerate(models):
            d = sc[sc["model"] == m].sort_values("n_train")
            st = "-" if i < 8 else "--"
            from ..plotting import SERIES
            c = SERIES[i % 8]
            axes[0].plot(d["n_train"], d["fit_s"], marker="o", ms=4, ls=st, color=c, label=M.DISPLAY[m])
            if m != "adaboost":          # off-scale (>120%); its values are in scaling_results.csv
                axes[1].plot(d["n_train"], d["val_wape_subset"] * 100, marker="o", ms=4, ls=st, color=c)
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel("training rows (log)")
        axes[0].set_yscale("log")
        axes[0].set_ylabel("fit time (s, log)")
        axes[1].set_ylabel("validation WAPE on analysis subset (%)")
        axes[0].set_title("Training time vs training-set size")
        axes[1].set_title("Accuracy vs training-set size (AdaBoost off scale, omitted)")
        axes[0].legend(ncol=2, fontsize=7)
        save(fig, cfg.figures / "efficiency_scaling.png")
