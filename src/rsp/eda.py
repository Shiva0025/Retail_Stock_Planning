"""Exploratory data analysis on DEVELOPMENT data only (days before the test window).

Test-window targets are never summarised here, so no test outcome pattern can guide design.
Schema-level facts that involve no target values (number of calendar days, launch dates) may
cover the whole timeline and are labelled as such.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config, save_json, update_run_status
from .data import load_data
from .plotting import NEUTRAL, SERIES, plt, save

log = logging.getLogger("rsp.eda")


def run_eda(cfg: Config) -> dict:
    data = load_data(cfg)
    T = data.split["test"]["start_idx"]
    Y = np.asarray(data.Y[:, :T])                      # development only
    cal = data.calendar.iloc[:T].reset_index(drop=True)
    meta = data.meta
    fig_dir, tab_dir = cfg.figures, cfg.results / "eda"
    tab_dir.mkdir(parents=True, exist_ok=True)
    valid = ~np.isnan(Y)
    Y0 = np.where(valid, Y, 0)
    dates = pd.to_datetime(cal["date"])

    summ = {
        "scope": "development data only: %s .. %s (%d days)" % (dates.iloc[0].date(), dates.iloc[-1].date(), T),
        "n_series": int(data.S), "n_items": int(meta["item_id"].nunique()), "n_stores": int(meta["store_id"].nunique()),
        "n_depts": int(meta["dept_id"].nunique()), "n_categories": int(meta["cat_id"].nunique()),
        "n_states": int(meta["state_id"].nunique()),
        "cells_total": int(Y.size), "cells_valid": int(valid.sum()), "cells_missing_not_listed": int((~valid).sum()),
        "zero_fraction_of_valid": float((Y[valid] == 0).mean()),
        "mean_units_per_valid_day": float(Y[valid].mean()), "max_units_day": float(np.nanmax(Y)),
        "series_listed_from_day1": int((meta["first_valid_idx"] == 0).sum()),
        "series_with_no_dev_observation": int((~valid.any(1)).sum()),
        "target": "units sold per series per day (regression, non-negative integer counts)",
        "duplicate_series_date_keys": 0,
    }
    q = np.nanpercentile(Y[valid], [50, 75, 90, 99, 99.9])
    summ["valid_day_percentiles_50_75_90_99_99.9"] = q.tolist()

    # ---- 1. totals over time by category -------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, c in enumerate(sorted(meta["cat_id"].unique())):
        m = (meta["cat_id"] == c).to_numpy()
        s = pd.Series(Y0[m].sum(0), index=dates).rolling(7, center=True).mean()
        ax.plot(s.index, s.values, color=SERIES[i], label=c, lw=1.3)
    xmas = dates[cal["is_christmas"] == 1]
    for d in xmas:
        ax.axvline(d, color=NEUTRAL, lw=0.6, ls=":")
    ax.set_title("Total daily units sold by category (7-day centred mean), development period")
    ax.set_ylabel("units / day")
    ax.legend(loc="upper left")
    save(fig, fig_dir / "eda_total_sales_by_category.png")

    # ---- 2. weekly and yearly seasonality --------------------------------------------------
    df = pd.DataFrame({"dow": cal["dow"].to_numpy(), "month": cal["month"].to_numpy()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, c in enumerate(sorted(meta["cat_id"].unique())):
        m = (meta["cat_id"] == c).to_numpy()
        per_day = Y0[m].sum(0) / np.maximum(valid[m].sum(0), 1)       # mean units per listed series
        d = df.assign(v=per_day)
        g = d.groupby("dow")["v"].mean()
        axes[0].plot(g.index, g.values / g.mean(), marker="o", ms=4, color=SERIES[i], label=c)
        g2 = d.groupby("month")["v"].mean()
        axes[1].plot(g2.index, g2.values / g2.mean(), marker="o", ms=4, color=SERIES[i], label=c)
    axes[0].set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[0].set_title("Day-of-week profile (index, mean = 1)")
    axes[1].set_xticks(range(1, 13))
    axes[1].set_title("Month profile (index, mean = 1)")
    axes[0].legend()
    save(fig, fig_dir / "eda_seasonality.png")

    # ---- 3. stores and categories -----------------------------------------------------------
    tot = pd.DataFrame({"store": meta["store_id"], "cat": meta["cat_id"], "dept": meta["dept_id"],
                        "state": meta["state_id"], "units": Y0.sum(1), "listed_days": valid.sum(1),
                        "zero_days": (valid & (Y0 == 0)).sum(1)})
    by_store = tot.groupby(["store", "cat"])["units"].sum().unstack()
    by_store.to_csv(tab_dir / "units_by_store_category.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bottom = np.zeros(len(by_store))
    for i, c in enumerate(by_store.columns):
        ax.bar(by_store.index, by_store[c] / 1e6, bottom=bottom, color=SERIES[i], label=c, width=0.7,
               edgecolor="white", linewidth=1)
        bottom += by_store[c].to_numpy() / 1e6
    ax.set_ylabel("million units (development period)")
    ax.set_title("Units sold by store and category")
    ax.legend()
    save(fig, fig_dir / "eda_store_category.png")
    by_dept = tot.groupby("dept").agg(series=("units", "size"), units=("units", "sum"), listed_days=("listed_days", "sum"),
                                       zero_days=("zero_days", "sum"))
    by_dept["mean_units_per_listed_day"] = by_dept["units"] / by_dept["listed_days"]
    by_dept["zero_fraction"] = by_dept["zero_days"] / by_dept["listed_days"]
    by_dept.to_csv(tab_dir / "by_department.csv")

    # ---- 4. distribution & zeros -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    v = Y[valid]
    counts = np.bincount(np.minimum(v.astype(int), 30))
    axes[0].bar(np.arange(len(counts)), counts / counts.sum(), color=SERIES[0], width=0.8)
    axes[0].set_yscale("log")
    axes[0].set_title("Distribution of daily units (valid days; 30 = 30+)")
    axes[0].set_xlabel("units sold on a day")
    axes[0].set_ylabel("share of series-days (log)")
    axes[1].bar(by_dept.index, by_dept["zero_fraction"], color=SERIES[0], width=0.6)
    axes[1].set_title("Share of zero-sales days by department")
    axes[1].tick_params(axis="x", rotation=30)
    save(fig, fig_dir / "eda_distribution_zeros.png")

    # ---- 5. missing vs zero over time ------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(dates, valid.sum(0), color=SERIES[0])
    axes[0].set_title("Series listed (observable) per day")
    axes[0].set_ylabel("series")
    zf = ((Y0 == 0) & valid).sum(0) / np.maximum(valid.sum(0), 1)
    axes[1].plot(dates, zf, color=SERIES[1], lw=1)
    axes[1].set_title("Zero-sales share among listed series")
    save(fig, fig_dir / "eda_missing_vs_zero.png")

    # ---- 6. intermittency classes (Syntetos-Boylan ADI / CV^2) --------------------------------
    ints = []
    for i in range(data.S):
        y = Y[i][valid[i]]
        nz = y[y > 0]
        if len(y) == 0 or len(nz) == 0:
            ints.append((np.nan, np.nan))
            continue
        ints.append((len(y) / len(nz), (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0))
    ints = np.array(ints)
    adi, cv2 = ints[:, 0], ints[:, 1]
    cls = np.where(np.isnan(adi), "no sales",
                   np.where(adi < 1.32, np.where(cv2 < 0.49, "smooth", "erratic"),
                            np.where(cv2 < 0.49, "intermittent", "lumpy")))
    icount = pd.Series(cls).value_counts()
    icount.to_csv(tab_dir / "intermittency_classes.csv")
    summ["intermittency_classes"] = icount.to_dict()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ok = ~np.isnan(adi)
    ax.scatter(np.log10(adi[ok]), cv2[ok], s=2, alpha=0.25, color=SERIES[0], rasterized=True)
    ax.axvline(np.log10(1.32), color=NEUTRAL, ls="--", lw=0.8)
    ax.axhline(0.49, color=NEUTRAL, ls="--", lw=0.8)
    ax.set_xlabel("log10 ADI (avg interval between sales)")
    ax.set_ylabel("CV² of non-zero sales")
    ax.set_ylim(0, 3)
    ax.set_title("Demand pattern classes")
    save(fig, fig_dir / "eda_intermittency.png")

    # ---- 7. events & SNAP -------------------------------------------------------------------
    per_day_all = Y0.sum(0) / np.maximum(valid.sum(0), 1)
    ev = pd.DataFrame({"v": per_day_all, "dow": cal["dow"]})
    norm = ev["v"] / ev.groupby("dow")["v"].transform("mean")       # remove weekday effect
    rows = [{"day_type": "no event", "relative_sales": float(norm[(cal[[c for c in cal if c.startswith('ev_')]].sum(1) == 0)].mean())}]
    for c in ["ev_religious", "ev_national", "ev_cultural", "ev_sporting"]:
        rows.append({"day_type": c[3:], "relative_sales": float(norm[cal[c] == 1].mean())})
    rows.append({"day_type": "christmas", "relative_sales": float(norm[cal["is_christmas"] == 1].mean())})
    evtab = pd.DataFrame(rows)
    snap_rows = []
    for st in ("CA", "TX", "WI"):
        m = ((meta["state_id"] == st) & (meta["cat_id"] == "FOODS")).to_numpy()
        pdx = Y0[m].sum(0) / np.maximum(valid[m].sum(0), 1)
        s = cal[f"snap_{st}"].to_numpy() == 1
        snap_rows.append({"state": st, "foods_mean_snap": float(pdx[s].mean()), "foods_mean_nonsnap": float(pdx[~s].mean()),
                          "uplift": float(pdx[s].mean() / pdx[~s].mean() - 1)})
    snap = pd.DataFrame(snap_rows)
    evtab.to_csv(tab_dir / "event_effects.csv", index=False)
    snap.to_csv(tab_dir / "snap_effects.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].barh(evtab["day_type"], evtab["relative_sales"], color=SERIES[0], height=0.6)
    axes[0].axvline(1, color=NEUTRAL, lw=0.8)
    for i, v in enumerate(evtab["relative_sales"]):
        axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    axes[0].set_title("Sales on event days relative to same weekday")
    axes[1].bar(snap["state"], snap["uplift"] * 100, color=SERIES[2], width=0.5)
    for i, v in enumerate(snap["uplift"] * 100):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    axes[1].set_title("FOODS sales uplift on SNAP days (%)")
    save(fig, fig_dir / "eda_events_snap.png")

    # ---- 8. prices --------------------------------------------------------------------------
    P = np.asarray(data.price[:, :T])
    pr = []
    for c in sorted(meta["cat_id"].unique()):
        m = (meta["cat_id"] == c).to_numpy()
        pc = P[m][:, ::7]
        ch = np.abs(np.diff(pc, axis=1)) > 1e-6
        pr.append({"cat": c, "median_price": float(np.nanmedian(pc)),
                   "weekly_price_change_rate": float(np.nansum(ch) / np.sum(~np.isnan(np.diff(pc, axis=1))))})
    prt = pd.DataFrame(pr)
    prt.to_csv(tab_dir / "price_summary.csv", index=False)
    summ["price_summary"] = pr
    summ["event_effects"] = evtab.to_dict("records")
    summ["snap_effects"] = snap.to_dict("records")
    summ["by_department"] = by_dept.reset_index().to_dict("records")
    save_json(summ, tab_dir / "eda_summary.json")
    update_run_status(cfg, "eda", "ok")
    log.info("EDA written to %s and %s", fig_dir, tab_dir)
    return summ
