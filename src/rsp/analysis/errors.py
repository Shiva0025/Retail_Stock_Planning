"""Analysis E — Error analysis across all models.

Run on the VALIDATION window (used for interpretation during development) and, after freezing,
on the TEST window (purely descriptive — it triggers no further tuning).

Groups are defined from development data available before the window's fit cutoff:
  * demand level: quintiles of each series' mean daily sales over its training history
  * day class: zero-demand day (y = 0); spike day (y > mean + 3·std of the series' training
    history and y >= 3); normal otherwise
plus store, state, category, department, day of week, event/Christmas days and history length.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from .. import models as M
from ..config import Config, save_json, update_run_status
from ..data import load_data
from ..metrics import grouped_wape, over_under_split, wape
from ..pipeline import Ctx, load_val_predictions

log = logging.getLogger("rsp.errors")


def _series_dev_stats(Y: np.ndarray, cutoff: int):
    H = Y[:, : cutoff + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # never-listed series -> NaN
        mean = np.nanmean(H, 1)
        std = np.nanstd(H, 1)
    return mean, std


def _frame(cfg: Config, window: str):
    data = load_data(cfg)
    Y = np.asarray(data.Y)
    if window == "validation":
        ids, preds = load_val_predictions(cfg)
        s, t, y = ids["series_idx"].to_numpy(), ids["t"].to_numpy(), ids["y"].to_numpy()
    else:
        pdir = cfg.preds_out / "test"
        base = pd.read_parquet(pdir / f"{M.BASELINES[0]}.parquet", columns=["series_id", "target_date", "y", "evaluated"])
        keep = base["evaluated"].to_numpy() if "evaluated" in base else np.ones(len(base), bool)
        base = base[keep].reset_index(drop=True)
        s = data.meta.set_index("id").loc[base["series_id"].astype(str), "series_idx"].to_numpy()
        t = ((pd.to_datetime(base["target_date"]) - data.date(0)).dt.days).to_numpy()
        y = base["y"].to_numpy()
        preds = {m: pd.read_parquet(pdir / f"{m}.parquet", columns=["y_hat"])["y_hat"].to_numpy()[keep]
                 for m in M.BASELINES + M.ML_MODELS if (pdir / f"{m}.parquet").exists()}
    cutoff = data.split[window]["fit_target_cutoff_idx"]
    mean, std = _series_dev_stats(Y, cutoff)
    meta, cal = data.meta, data.calendar
    df = pd.DataFrame({"series_idx": s, "t": t, "y": y})
    for c in ("store_id", "state_id", "cat_id", "dept_id"):
        df[c] = meta[c].to_numpy()[s]
    df["date"] = pd.to_datetime(cal["date"]).to_numpy()[t]
    df["dow"] = cal["dow"].to_numpy()[t]
    ev = cal[["ev_religious", "ev_national", "ev_cultural", "ev_sporting"]].to_numpy().sum(1)
    df["day_type"] = np.where(cal["is_christmas"].to_numpy()[t] == 1, "christmas",
                              np.where(ev[t] > 0, "event day", "regular day"))
    m = mean[s]
    elig = np.isfinite(mean)
    edges = np.nanquantile(mean[elig], [0.2, 0.4, 0.6, 0.8])
    labels = [f"Q1 (<{edges[0]:.2f}/day)", f"Q2 ({edges[0]:.2f}-{edges[1]:.2f})", f"Q3 ({edges[1]:.2f}-{edges[2]:.2f})",
              f"Q4 ({edges[2]:.2f}-{edges[3]:.2f})", f"Q5 (>{edges[3]:.2f}/day)"]
    lvl = np.searchsorted(edges, np.nan_to_num(m, nan=0.0), side="right")
    df["demand_level"] = pd.Categorical(np.array(labels)[lvl], categories=labels, ordered=True)
    df.loc[~np.isfinite(m), "demand_level"] = np.nan
    spike = (y > np.nan_to_num(m) + 3 * np.nan_to_num(std[s])) & (y >= 3)
    df["day_class"] = np.where(y == 0, "zero demand", np.where(spike, "spike (>mean+3sd)", "normal"))
    first = meta["first_valid_idx"].to_numpy()[s]
    age = t - 14 - first + 1
    df["history_at_origin"] = pd.cut(age, [-10**6, 0, 27, 181, 363, 10**6],
                                     labels=["none", "1-27 d", "28-181 d", "182-363 d", ">=364 d"])
    return df, preds


def run_errors(cfg: Config):
    out_root = cfg.results / "analysis" / "errors"
    summary = {}
    for window in ("validation", "test"):
        if window == "test" and not (cfg.preds_out / "test").exists():
            log.warning("no test predictions yet; skipping test error analysis")
            continue
        out = out_root / window
        out.mkdir(parents=True, exist_ok=True)
        df, preds = _frame(cfg, window)
        models = [m for m in M.BASELINES + M.ML_MODELS if m in preds]
        overall, long = [], []
        for m in models:
            yh = preds[m]
            r = {"model": m, "display": M.DISPLAY[m], "wape": wape(df["y"], yh), **over_under_split(df["y"], yh)}
            zero = df["y"].to_numpy() == 0
            ae = np.abs(yh - df["y"].to_numpy())
            r["share_abs_err_on_zero_days"] = float(ae[zero].sum() / ae.sum())
            r["mean_yhat_on_zero_days"] = float(yh[zero].mean())
            sp = (df["day_class"] == "spike (>mean+3sd)").to_numpy()
            r["wape_spike_days"] = wape(df["y"][sp], yh[sp])
            r["under_share_spike_days"] = over_under_split(df["y"][sp], yh[sp])["under_share"]
            overall.append(r)
            d = df.assign(y_hat=yh)
            for g in ["store_id", "state_id", "cat_id", "dept_id", "demand_level", "day_class", "dow", "day_type",
                      "history_at_origin"]:
                gw = grouped_wape(d, g)
                gw = gw.rename(columns={g: "group"})
                gw["group"] = gw["group"].astype(str)
                gw.insert(0, "grouping", g)
                gw.insert(0, "model", m)
                long.append(gw)
        ov = pd.DataFrame(overall).sort_values("wape")
        ov.to_csv(out / "overall_error_profile.csv", index=False)
        lg = pd.concat(long, ignore_index=True)
        lg.to_csv(out / "grouped_errors.csv", index=False)
        # residual correlation between models and shared hardest series
        yv = df["y"].to_numpy(np.float32)
        R = np.stack([preds[m].astype(np.float32) - yv for m in models], 1)
        samp = np.random.default_rng(cfg.seed).choice(len(R), size=min(1_000_000, len(R)), replace=False)
        corr = pd.DataFrame(np.corrcoef(R[samp].T), index=models, columns=models)   # seeded 1M-row sample
        corr.to_csv(out / "residual_correlation.csv")
        ser_err = pd.DataFrame({m: np.bincount(df["series_idx"], weights=np.abs(R[:, i]))
                                for i, m in enumerate(models)})
        top = {m: set(ser_err[m].nlargest(500).index) for m in models}
        jac = pd.DataFrame([[len(top[a] & top[b]) / len(top[a] | top[b]) for b in models] for a in models],
                           index=models, columns=models)
        jac.to_csv(out / "top500_series_overlap_jaccard.csv")
        best = ov[ov["model"].isin(M.ML_MODELS)].iloc[0]["model"]
        meta = load_data(cfg).meta
        hard = ser_err[best].nlargest(20)
        sales = np.bincount(df["series_idx"], weights=df["y"])
        hard_tab = pd.DataFrame({"series_id": meta["id"].to_numpy()[hard.index], f"abs_err_{best}": hard.values,
                                 "sum_actual": sales[hard.index],
                                 "share_of_total_abs_err": hard.values / ser_err[best].sum()})
        hard_tab.to_csv(out / "hardest_series.csv", index=False)
        daily = []
        for m in models:
            d = df.assign(y_hat=preds[m])
            g = grouped_wape(d, "date")
            g["model"] = m
            daily.append(g)
        pd.concat(daily).to_csv(out / "daily_wape.csv", index=False)
        _plots(cfg, window, df, preds, models, ov, lg, corr)
        summary[window] = {"n_rows": len(df), "best_ml_model": best, "overall": ov.to_dict("records")}
        log.info("error analysis %s done (%d rows)", window, len(df))
    save_json(summary, out_root / "error_summary.json")
    update_run_status(cfg, "errors", "ok", windows=list(summary))
    return summary


def _plots(cfg, window, df, preds, models, ov, lg, corr):
    from ..plotting import NEUTRAL, SEQ, SERIES, plt, save
    tag = "val" if window == "validation" else "test"
    fd = cfg.figures
    order = list(ov["model"])
    # 1. over vs under share
    fig, ax = plt.subplots(figsize=(9, 4))
    yy = np.arange(len(order))
    o = ov.set_index("model").loc[order]
    ax.barh(yy, o["over_share"] * o["wape"] * 100, color=SERIES[1], height=0.6, label="over-prediction (excess stock)")
    ax.barh(yy, o["under_share"] * o["wape"] * 100, left=o["over_share"] * o["wape"] * 100, color=SERIES[0], height=0.6,
            label="under-prediction (lost sales)", edgecolor="white", linewidth=1)
    ax.set_yticks(yy, [M.DISPLAY[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("WAPE (%) split by error direction")
    ax.set_title(f"Where the error comes from ({window} window)")
    ax.legend(loc="lower right")
    save(fig, fd / f"errors_{tag}_over_under.png")
    # 2. heatmaps by grouping
    for g, title in [("demand_level", "demand level (defined on development data)"), ("cat_id", "category"),
                     ("store_id", "store"), ("day_class", "day class"), ("history_at_origin", "history length at origin")]:
        p = lg[lg["grouping"] == g].pivot(index="model", columns="group", values="wape").loc[order] * 100
        if g == "demand_level":
            p = p[sorted(p.columns)]
        fig, ax = plt.subplots(figsize=(1.6 + 1.25 * p.shape[1], 0.42 * len(order) + 1.4))
        vals = p.to_numpy()
        finite = vals[np.isfinite(vals)]
        vmax = np.nanpercentile(finite, 98) if finite.size else 1
        im = ax.imshow(np.clip(vals, 0, vmax), cmap=SEQ, aspect="auto", vmin=np.nanmin(finite) if finite.size else 0, vmax=vmax)
        ax.set_xticks(range(p.shape[1]), p.columns, rotation=25, ha="right")
        ax.set_yticks(range(len(order)), [M.DISPLAY[m] for m in order])
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = vals[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}" if v < 1000 else "∞", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.6 * vmax else "#0b0b0b")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8).set_label("WAPE (%)")
        ax.set_title(f"WAPE by {title} — {window}")
        save(fig, fd / f"errors_{tag}_by_{g}.png")
    # 3. daily WAPE over time (best 3 ML + baselines)
    ml_order = [m for m in order if m in M.ML_MODELS][:3]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, m in enumerate(ml_order + ["baseline_moving_avg_28"]):
        d = grouped_wape(df.assign(y_hat=preds[m]), "date")
        ax.plot(d["date"], d["wape"] * 100, lw=1.2, color=SERIES[i] if not m.startswith("baseline") else NEUTRAL,
                label=M.DISPLAY[m])
    for d in df.loc[df["day_type"] != "regular day", "date"].unique():
        ax.axvline(d, color=NEUTRAL, lw=0.5, ls=":")
    ax.set_ylabel("daily pooled WAPE (%)")
    ax.set_title(f"Daily WAPE over the {window} window (dotted = event days)")
    ax.legend(ncol=4, loc="upper left")
    save(fig, fd / f"errors_{tag}_daily.png")
    # 4. residual vs actual (binned) for best 3 ML
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bins = np.array([0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 1e9])
    lab = ["0", "1", "2", "3-4", "5-7", "8-12", "13-20", "21-33", "34-54", "55+"]
    b = np.digitize(df["y"].to_numpy(), bins) - 1
    for i, m in enumerate(ml_order):
        r = preds[m] - df["y"].to_numpy()
        mean_r = pd.Series(r).groupby(b).mean()
        ax.plot(mean_r.index, mean_r.values, marker="o", ms=4, color=SERIES[i], label=M.DISPLAY[m])
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    ax.set_xticks(range(len(lab)), lab)
    ax.set_xlabel("actual units on the day")
    ax.set_ylabel("mean residual ŷ − y")
    ax.set_title(f"Residual vs actual demand ({window})")
    ax.legend()
    save(fig, fd / f"errors_{tag}_residual_vs_actual.png")
    # 5. residual correlation
    fig, ax = plt.subplots(figsize=(7.5, 6))
    c = corr.loc[order, order]
    im = ax.imshow(c.to_numpy(), cmap=SEQ, vmin=max(0.0, float(np.nanmin(c.to_numpy()))), vmax=1)
    ax.set_xticks(range(len(order)), [M.DISPLAY[m] for m in order], rotation=45, ha="right")
    ax.set_yticks(range(len(order)), [M.DISPLAY[m] for m in order])
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if c.iat[i, j] > 0.8 else "#0b0b0b")
    ax.grid(False)
    ax.set_title(f"Correlation of residuals between models ({window})")
    save(fig, fd / f"errors_{tag}_residual_correlation.png")
