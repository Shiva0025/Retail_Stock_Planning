"""WRMSSE (official M5 metric) on the PROJECT protocol, as a supporting metric next to WAPE.

Computed from saved predictions only (no fitting, nothing selected on the test window).
For each window (validation, test):
  * series        = the eligible series of that window (same rows as WAPE)
  * history       = all days before the window start (scale and dollar weights use only this)
  * forecasts     = each day's 14-day-ahead forecast; days on which an item is not listed count as 0 / 0
This differs from Kaggle's protocol (one origin, 28 days), so values are NOT comparable to the
leaderboard; the leaderboard comparison is in kaggle/README.md.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .. import models as M
from ..config import Config, save_json, update_run_status
from ..data import load_data
from ..metrics import m5_aggregation_matrix, wrmsse
from ..pipeline import load_val_predictions

log = logging.getLogger("rsp.wrmsse")


def run_wrmsse(cfg: Config):
    data = load_data(cfg)
    Y0 = np.nan_to_num(np.asarray(data.Y), nan=0.0)
    out = cfg.results / "analysis" / "wrmsse"
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for window in ("validation", "test"):
        w = data.split[window]
        s0, n = w["start_idx"], w["n_days"]
        elig = data.eligible_series(window)
        meta = data.meta[elig].reset_index(drop=True)
        A, lvl = m5_aggregation_matrix(meta)
        hist = Y0[elig, :s0]
        price = np.nan_to_num(np.asarray(data.price[elig, s0 - 28:s0]), nan=0.0)
        dollars = (Y0[elig, s0 - 28:s0] * price).sum(1)
        actual = Y0[elig, s0:s0 + n]
        if window == "test":
            preds = {m: np.nan_to_num(np.load(cfg.preds_out / "test_wide" / f"{m}_yhat.npy"), nan=0.0)[elig]
                     for m in M.BASELINES + M.ML_MODELS if (cfg.preds_out / "test_wide" / f"{m}_yhat.npy").exists()}
        else:
            ids, vp = load_val_predictions(cfg)
            pos = np.full(data.S, -1)
            pos[np.flatnonzero(elig)] = np.arange(elig.sum())
            preds = {}
            for m, yhat in vp.items():
                W = np.zeros((elig.sum(), n), np.float32)
                W[pos[ids["series_idx"].to_numpy()], ids["t"].to_numpy() - s0] = yhat
                preds[m] = W
        for m, F in preds.items():
            score, per = wrmsse(hist, dollars, actual, F, A, lvl)
            rows.append({"window": window, "model": m, "display": M.DISPLAY[m], "wrmsse": score,
                         **{f"level_{k}": v for k, v in per.items()}})
            log.info("WRMSSE %-10s %-26s %.4f", window, m, score)
        summary[window] = {"series": int(elig.sum()), "days": n, "start": w["start_date"]}
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "wrmsse_project_protocol.csv", index=False)
    save_json({**summary, "note": __doc__}, out / "wrmsse_setup.json")
    _plot(cfg, tab)
    update_run_status(cfg, "wrmsse", "ok")
    return tab


def _plot(cfg, tab):
    from ..plotting import FAMILY, family_legend, family_of, plt, save
    t = tab[tab["window"] == "test"].sort_values("wrmsse")
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(t) + 1.4))
    y = np.arange(len(t))
    ax.barh(y, t["wrmsse"], color=[FAMILY[family_of(m)] for m in t["model"]], height=0.62)
    ax.set_yticks(y, t["display"])
    ax.invert_yaxis()
    for i, v in enumerate(t["wrmsse"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(t["wrmsse"].min() * 0.9, t["wrmsse"].max() * 1.06)
    ax.set_xlabel("WRMSSE (lower is better)")
    ax.set_title("Test WRMSSE — project protocol (14-day-ahead, 194 days); not leaderboard-comparable")
    family_legend(ax, outside=True)
    save(fig, cfg.figures / "benchmark_test_wrmsse.png")
