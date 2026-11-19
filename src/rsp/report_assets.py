"""Builds report figures and Markdown tables from saved results (no training)."""
from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd

from . import models as M
from .audit import audit_tables
from .config import Config, load_json, save_json, update_run_status
from .data import load_data
from .features import ALL_FEATURES, FEATURE_GROUPS, FeatureBuilder
from .plotting import FAMILY, NEUTRAL, SERIES, family_legend, family_of, plt, save

log = logging.getLogger("rsp.report")


def md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pipeline_diagram(path):
    stages = [("1  Inspect & validate", "raw CSVs → arrays, checks"), ("2  Calendar & split", "D=1941, n_test=194"),
              ("3  EDA (dev only)", "figures, tables"), ("4  Column audit", "static / known / outcome"),
              ("5  Features at t−14", "lags, rolling, calendar, price"), ("6  Validation & tuning", "fit ≤ V−14, score val"),
              ("7  Benchmark", "DT, RF, 6 boosting, PCA"), ("8  Stock policy", "q=ŷ vs ŷ+k·σ"),
              ("9  Analyses A·C·E", "ablation, efficiency, errors"), ("10  Freeze → final test", "fit ≤ T−14, score once"),
              ("11  Artifacts & report", "models, predictions"), ("12  Streamlit UI", "reads artifacts only")]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.axis("off")
    ax.grid(False)
    for i, (a, b) in enumerate(stages):
        r, c = divmod(i, 6)
        x, y = c * 2.0, 1.6 - r * 1.6
        col = SERIES[0] if i < 9 else SERIES[1]
        ax.add_patch(plt.Rectangle((x, y), 1.75, 1.0, facecolor="white", edgecolor=col, lw=1.6, zorder=2))
        ax.text(x + 0.875, y + 0.64, a, ha="center", va="center", fontsize=8.5, weight="bold", color="#0b0b0b")
        ax.text(x + 0.875, y + 0.3, b, ha="center", va="center", fontsize=7.5, color="#52514e")
        if i % 6 != 5:
            ax.annotate("", xy=(x + 2.0, y + 0.5), xytext=(x + 1.75, y + 0.5),
                        arrowprops=dict(arrowstyle="->", color=NEUTRAL))
    ax.annotate("", xy=(0.875, 1.0 + 0.0), xytext=(10.875, 1.6), arrowprops=dict(arrowstyle="->", color=NEUTRAL,
                                                                                   connectionstyle="arc3,rad=0.08"))
    ax.set_xlim(-0.1, 12)
    ax.set_ylim(-0.1, 2.7)
    ax.set_title("Pipeline: blue = development data only; orange = after freezing (test used once)")
    save(fig, path)


def worked_example(cfg: Config, data, item="FOODS_3_090", store="CA_3", target="2016-01-20") -> dict:
    meta = data.meta
    hit = np.flatnonzero(((meta["item_id"] == item) & (meta["store_id"] == store)).to_numpy())
    s = int(hit[0]) if len(hit) else 0            # smoke subsets may not contain the example series
    series = meta["id"].iloc[s]
    t = data.idx_of(target)
    o = t - cfg.horizon
    fb = FeatureBuilder(data, cfg.horizon)
    row = fb.build_day(t, np.array([s])).iloc[0]
    y = np.asarray(data.Y[s])
    win = [(str(data.date(i).date()), None if np.isnan(y[i]) else float(y[i])) for i in range(o - 6, o + 1)]
    return {"series": series, "target_date": str(data.date(t).date()), "origin": str(data.date(o).date()),
            "last_7_known_days": win, "forbidden_days": f"{data.date(o + 1).date()} .. {data.date(t).date()}",
            "features": {k: float(row[k]) for k in ALL_FEATURES},
            "actual_on_target": None if np.isnan(y[t]) else float(y[t])}


def build_report_assets(cfg: Config):
    fd, td = cfg.figures, cfg.path("figures_dir").parent / "tables"
    td.mkdir(parents=True, exist_ok=True)
    data = load_data(cfg)
    pipeline_diagram(fd / "pipeline_diagram.png")
    raw, eng = audit_tables()
    raw.to_csv(td / "column_audit.csv", index=False)
    (td / "column_audit.md").write_text(md_table(raw) + "\n\n" + md_table(eng) + "\n")
    ex = worked_example(cfg, data)
    save_json(ex, td / "worked_example.json")

    res = cfg.results
    # ---- validation benchmark ----
    vs = pd.read_csv(res / "validation" / "validation_summary.csv")
    tl = pd.read_csv(res / "validation" / "tuning_log.csv")
    vs_md = vs[["display", "val_wape", "n_configs", "tuning_fit_s_total", "params"]].copy()
    vs_md["val_wape"] = (vs_md["val_wape"] * 100).round(2)
    vs_md = vs_md.rename(columns={"val_wape": "val WAPE %", "tuning_fit_s_total": "tuning fit s"})
    (td / "validation_summary.md").write_text(md_table(vs_md, "{:.1f}"))
    tl_md = tl[["model", "params", "val_wape", "fit_s", "predict_s"]].copy()
    tl_md["val_wape"] = (tl_md["val_wape"] * 100).round(2)
    (td / "tuning_log.md").write_text(md_table(tl_md, "{:.2f}"))
    _bar(vs, "val_wape", fd / "benchmark_validation_wape.png", "Validation WAPE by model (lower is better)")

    # ---- PCA ----
    ev = pd.read_csv(res / "validation" / "pca_explained_variance.csv")
    sweep = tl[tl["model"].isin(M.PCA_MODELS)].copy()
    sweep["n_comp"] = sweep["params"].str.extract(r"'n_components': (\w+)")[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(ev["component"], ev["explained_variance_ratio"] * 100, color=SERIES[0], width=0.7)
    axes[0].plot(ev["component"], ev["cumulative"] * 100, color=SERIES[1], marker="o", ms=3, label="cumulative")
    axes[0].set_xlabel("principal component")
    axes[0].set_ylabel("explained variance (%)")
    axes[0].set_title("PCA on the 23 numeric features (training rows only)")
    axes[0].legend()
    n_num = len(ev)
    for i, (m, ref) in enumerate([("pca_ridge", "ridge"), ("pca_lightgbm", "lightgbm")]):
        d = sweep[sweep["model"] == m].copy()
        d["k"] = d["n_comp"].replace("None", str(n_num)).astype(int)
        d = d.sort_values("k")
        axes[1].plot(d["k"], d["val_wape"] * 100, marker="o", ms=4, color=SERIES[i * 2], label=M.DISPLAY[m])
        refv = vs.set_index("model").loc[ref, "val_wape"] * 100
        axes[1].axhline(refv, color=SERIES[i * 2], ls=":", lw=1)
        axes[1].annotate(f"{'Ridge' if ref == 'ridge' else 'LightGBM'} without PCA", (d["k"].min(), refv), fontsize=7, xytext=(0, 3),
                         textcoords="offset points", color="#52514e")
    axes[1].set_xlabel("number of components kept")
    axes[1].set_ylabel("validation WAPE (%)")
    axes[1].set_title("Component selection on validation")
    axes[1].legend()
    save(fig, fd / "pca_analysis.png")
    ev_md = ev.head(12).copy()
    ev_md[["explained_variance_ratio", "cumulative"]] *= 100
    (td / "pca_explained_variance.md").write_text(md_table(ev_md, "{:.2f}"))
    sweep_md = sweep[["model", "n_comp", "val_wape", "fit_s"]].copy()
    sweep_md["val_wape"] = (sweep_md["val_wape"] * 100).round(2)
    (td / "pca_sweep.md").write_text(md_table(sweep_md, "{:.2f}"))
    lo = pd.read_csv(res / "validation" / "pca_loadings_top5.csv", index_col=0)
    (td / "pca_loadings.md").write_text(md_table(lo.reset_index().rename(columns={"index": "feature"}), "{:+.2f}"))

    # ---- policy (validation) ----
    pol = pd.read_csv(res / "validation" / "policy_selection.csv")
    pol_md = pol.copy()
    pol_md["display"] = pol_md["model"].map(M.DISPLAY)
    (td / "policy_selection.md").write_text(md_table(pol_md[["display", "val_wape", "k_selected",
                                                             "val_nsc_prov_baseline_q=yhat", "val_nsc_prov_policy"]]))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    spec = load_json(res / "frozen_spec.json") if (res / "frozen_spec.json").exists() else None
    pref = spec["preferred_model"] if spec else pol.iloc[0]["model"]
    for i, m in enumerate([pref, "baseline_moving_avg_28"]):
        k = pd.read_csv(res / "validation" / f"policy_k_curve_{m}.csv")
        ax.plot(k["k"], k["nsc_prov"], marker="o", ms=4, color=SERIES[0] if i == 0 else NEUTRAL, label=M.DISPLAY[m])
    ax.set_xlabel("safety factor k  (q = ŷ + k·σ28)")
    ax.set_ylabel("provisional stocking cost (validation)")
    ax.set_title(f"Choosing k on validation (c_u={cfg.cost['c_u']}, c_o={cfg.cost['c_o']}; PROVISIONAL cost)")
    ax.legend()
    save(fig, fd / "policy_k_selection.png")

    # ---- final test ----
    if (res / "final" / "test_metrics.csv").exists():
        tm = pd.read_csv(res / "final" / "test_metrics.csv")
        cols = ["display", "wape", "mae", "rmse", "bias", "nsc_prov_baseline", "nsc_prov_policy", "k_policy",
                "fill_rate_baseline", "fill_rate_policy"]
        tmd = tm[cols].copy()
        for c in ("wape", "bias", "fill_rate_baseline", "fill_rate_policy"):
            tmd[c] = (tmd[c] * 100).round(2)
        (td / "test_metrics.md").write_text(md_table(tmd, "{:.3f}"))
        _bar(tm.rename(columns={"wape": "test_wape"}), "test_wape", fd / "benchmark_test_wape.png",
             "Final TEST WAPE by model (frozen configurations, single evaluation)")
        sens_cols = [c for c in tm.columns if c.startswith("nsc_prov_ratio")]
        if sens_cols:
            rows = []
            for r in cfg.cost["sensitivity_ratios"]:
                r = str(float(r)) if f"nsc_prov_ratio{float(r)}_baseline" in tm.columns else str(r)
                for _, x in tm.iterrows():
                    rows.append({"model": x["display"], "c_u/c_o": r, "q=ŷ": x[f"nsc_prov_ratio{r}_baseline"],
                                 "q=ŷ+kσ": x[f"nsc_prov_ratio{r}_policy"]})
            sens = pd.DataFrame(rows)
            sens.to_csv(td / "cost_sensitivity_test.csv", index=False)
            piv = sens[sens["model"].isin([M.DISPLAY[pref], M.DISPLAY["baseline_moving_avg_28"]])]
            (td / "cost_sensitivity_test.md").write_text(md_table(piv, "{:.4f}"))
        # val vs test consistency
        both = vs.set_index("model")[["val_wape"]].join(tm.set_index("model")[["wape"]]).dropna()
        fig, ax = plt.subplots(figsize=(5, 4))
        for m, r in both.iterrows():
            ax.scatter(r["val_wape"] * 100, r["wape"] * 100, color=FAMILY[family_of(m)], s=36, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.annotate(M.DISPLAY[m], (r["val_wape"] * 100, r["wape"] * 100), fontsize=6.5, xytext=(3, 2),
                        textcoords="offset points", color="#52514e")
        lim = [both.min().min() * 100 - 1, both.max().max() * 100 + 1]
        ax.plot(lim, lim, color=NEUTRAL, lw=0.8, ls=":")
        ax.set_xlabel("validation WAPE (%)")
        ax.set_ylabel("test WAPE (%)")
        ax.set_title("Validation ranking vs test ranking")
        save(fig, fd / "val_vs_test_wape.png")
        _importances(cfg, fd, td)
        cov = load_json(res / "final" / "coverage.json")
        (td / "coverage.md").write_text(
            f"Evaluated rows: {cov['n_eval_rows']:,} (expected {cov['expected_eligible_rows']:,}); "
            f"series: {cov['n_eval_series']:,}; excluded series: {cov['excluded_series']}.\n")
    update_run_status(cfg, "report", "ok")
    log.info("report assets written")


def _bar(df, col, path, title):
    d = df.sort_values(col)
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(d) + 1.2))
    y = np.arange(len(d))
    ax.barh(y, d[col] * 100, color=[FAMILY[family_of(m)] for m in d["model"]], height=0.62)
    ax.set_yticks(y, [M.DISPLAY[m] for m in d["model"]])
    ax.invert_yaxis()
    for i, v in enumerate(d[col] * 100):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=7.5, color="#0b0b0b")
    lo = (d[col] * 100).min()
    ax.set_xlim(lo - 6, (d[col] * 100).max() + 4)
    ax.set_xlabel("WAPE (%)")
    ax.set_title(title)
    family_legend(ax, outside=True)
    save(fig, path)


def _importances(cfg, fd, td):
    """Built-in importances of the final tree models, summed per feature group and normalised."""
    rows = []
    for m in ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost", "lightgbm", "catboost"]:
        p = cfg.models_out / "final" / f"{m}.joblib"
        if not p.exists():
            continue
        mod = joblib.load(p)
        if m == "lightgbm":
            imp = mod.booster_.feature_importance(importance_type="gain")
        elif m == "catboost":
            imp = mod.get_feature_importance()
        else:
            imp = mod.feature_importances_
        imp = np.asarray(imp, float)
        imp = imp / imp.sum()
        for g, cols in FEATURE_GROUPS.items():
            rows.append({"model": m, "group": g, "importance": float(sum(imp[ALL_FEATURES.index(c)] for c in cols))})
        del mod
    if not rows:
        return
    df = pd.DataFrame(rows)
    piv = df.pivot(index="group", columns="model", values="importance")
    piv.to_csv(td / "importance_by_group.csv")
    (td / "importance_by_group.md").write_text(md_table((piv * 100).round(1).reset_index(), "{:.1f}"))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    groups = list(FEATURE_GROUPS)
    x = np.arange(len(piv.columns))
    bottom = np.zeros(len(x))
    for i, g in enumerate(groups):
        v = piv.loc[g].to_numpy() * 100
        ax.bar(x, v, bottom=bottom, color=SERIES[i % 8], label=g, width=0.65, edgecolor="white", linewidth=1)
        bottom += v
    ax.set_xticks(x, [M.DISPLAY[m] for m in piv.columns], rotation=20, ha="right")
    ax.set_ylabel("share of importance (%)")
    ax.set_title("Built-in feature importance by group (final models; impurity/gain based)")
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(fig, fd / "importance_by_group.png")
