"""Forecast-accuracy metrics (WAPE, ...), the official NSC decision metric and WRMSSE.

WAPE (official primary metric; formula is the standard pooled definition):
    WAPE = sum_i |y_i - yhat_i| / sum_i |y_i|      pooled over ALL evaluated rows
Returned as a ratio; reports display it as a percentage (x100).
If sum|y| == 0 the metric is undefined: we return NaN (and callers report it) instead of adding
an epsilon that would silently produce a huge, meaningless number.

NSC (decision metric) — official course definition, supplied by the course staff (§7.2):
NSC = (c_u * sum max(y - q, 0) + c_o * sum max(q - y, 0)) / sum y with c_u = 2, c_o = 1 for every team.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, yhat) -> float:
    y = np.asarray(y, np.float64)
    yhat = np.asarray(yhat, np.float64)
    denom = np.abs(y).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y - yhat).sum() / denom)


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, np.float64) - yhat))) if len(y) else float("nan")


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, np.float64) - yhat) ** 2))) if len(y) else float("nan")


def bias(y, yhat) -> float:
    """Signed relative bias: sum(yhat - y) / sum(y). Positive = over-forecasting."""
    y = np.asarray(y, np.float64)
    d = y.sum()
    return float((np.asarray(yhat, np.float64) - y).sum() / d) if d else float("nan")


def over_under_split(y, yhat) -> dict:
    """Share of total absolute error coming from over- vs under-prediction."""
    e = np.asarray(yhat, np.float64) - np.asarray(y, np.float64)
    tot = np.abs(e).sum()
    return {"over_share": float(e[e > 0].sum() / tot) if tot else float("nan"),
            "under_share": float(-e[e < 0].sum() / tot) if tot else float("nan"),
            "frac_rows_over": float((e > 0).mean()) if len(e) else float("nan"),
            "frac_rows_under": float((e < 0).mean()) if len(e) else float("nan")}


def nsc(y, q, c_u: float = 2.0, c_o: float = 1.0) -> float:
    """Normalised Stocking Cost — the OFFICIAL course definition (problem statement §7.2):

        NSC = ( c_u * sum max(y - q, 0)  +  c_o * sum max(q - y, 0) ) / sum y,   c_u = 2, c_o = 1

    (cost per unit of realised demand; with c_u = c_o = 1 and q = yhat it equals WAPE).
    Returns NaN if sum y == 0 (no epsilon).
    """
    y = np.asarray(y, np.float64)
    q = np.asarray(q, np.float64)
    d = y.sum()
    if d == 0:
        return float("nan")
    cost = c_u * np.clip(y - q, 0, None) + c_o * np.clip(q - y, 0, None)
    return float(cost.sum() / d)


def fill_rate(y, q) -> float:
    """Fraction of realised demand that the stock q would have covered."""
    y = np.asarray(y, np.float64)
    d = y.sum()
    return float(np.minimum(y, q).sum() / d) if d else float("nan")


def summarize(y, yhat, q=None, c_u=2.0, c_o=1.0) -> dict:
    out = {"n_rows": int(len(y)), "sum_actual": float(np.sum(y)), "wape": wape(y, yhat), "mae": mae(y, yhat),
           "rmse": rmse(y, yhat), "bias": bias(y, yhat)}
    out["nsc_baseline"] = nsc(y, yhat, c_u, c_o)   # q = yhat
    out["fill_rate_baseline"] = fill_rate(y, yhat)
    if q is not None:
        out["nsc_policy"] = nsc(y, q, c_u, c_o)
        out["fill_rate_policy"] = fill_rate(y, q)
        out["mean_q_policy"] = float(np.mean(q))
    return out


def grouped_wape(df: pd.DataFrame, by, y="y", yhat="y_hat") -> pd.DataFrame:
    """Per-group pooled WAPE (a *subgroup* summary — distinct from the overall pooled WAPE)."""
    g = df.assign(_ae=(df[y] - df[yhat]).abs(), _e=df[yhat] - df[y]).groupby(by, observed=True)
    out = g.agg(n_rows=(y, "size"), sum_actual=(y, "sum"), sum_abs_err=("_ae", "sum"), sum_err=("_e", "sum"))
    out["wape"] = np.where(out["sum_actual"] > 0, out["sum_abs_err"] / out["sum_actual"].where(out["sum_actual"] > 0), np.nan)
    out["bias"] = np.where(out["sum_actual"] > 0, out["sum_err"] / out["sum_actual"].where(out["sum_actual"] > 0), np.nan)
    out["mae"] = out["sum_abs_err"] / out["n_rows"]
    return out.reset_index()


# ------------------------------------------------------------------------------------------------
# WRMSSE — the official M5 competition metric (Makridakis et al., M5 Participants Guide)
# ------------------------------------------------------------------------------------------------
M5_LEVELS = [None, ["state_id"], ["store_id"], ["cat_id"], ["dept_id"], ["state_id", "cat_id"],
             ["state_id", "dept_id"], ["store_id", "cat_id"], ["store_id", "dept_id"], ["item_id"],
             ["item_id", "state_id"], ["item_id", "store_id"]]


def m5_aggregation_matrix(meta: pd.DataFrame):
    """Sparse [42,840 x S] matrix summing bottom series into the 12 M5 levels, plus a level index."""
    import scipy.sparse as sp
    mats, lvl = [], []
    for i, keys in enumerate(M5_LEVELS):
        codes = np.zeros(len(meta), int) if keys is None else \
            pd.factorize(meta[keys].astype(str).agg("|".join, axis=1))[0]
        n = codes.max() + 1
        mats.append(sp.csr_matrix((np.ones(len(meta)), (codes, np.arange(len(meta)))), shape=(n, len(meta))))
        lvl.append(np.full(n, i))
    return sp.vstack(mats).tocsr(), np.concatenate(lvl)


def wrmsse(train_units, dollars_last28, actual, forecast, A, lvl) -> tuple[float, dict]:
    """Weighted RMSSE over the 12 M5 aggregation levels.

    train_units   [S, T]  history before the evaluation window (0 = no sale / not yet listed)
    dollars_last28 [S]    units x price over the last 28 history days (level weights)
    actual, forecast [S, H]
    scale  = mean squared one-step naive difference of each aggregated series, from its first non-zero sale
    RMSSE  = sqrt(mean((y - yhat)^2) / scale);   WRMSSE = mean over levels of the dollar-weighted RMSSE
    """
    tr = A @ train_units
    first = np.argmax(tr > 0, axis=1)
    d = np.diff(tr, axis=1) ** 2
    mask = np.arange(d.shape[1])[None, :] >= first[:, None]
    scale = (d * mask).sum(1) / np.maximum(mask.sum(1), 1)
    w = A @ dollars_last28
    err = np.asarray((A @ actual - A @ forecast)) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        rmsse = np.sqrt(err.mean(1) / np.where(scale > 0, scale, np.nan))
    per_level = {}
    for i in range(len(M5_LEVELS)):
        m = lvl == i
        per_level[i + 1] = float(np.nansum(w[m] / w[m].sum() * rmsse[m]))
    return float(np.mean(list(per_level.values()))), per_level
