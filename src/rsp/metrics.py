"""Forecast-accuracy and (provisional) stocking-cost metrics.

WAPE (official primary metric; formula is the standard pooled definition):
    WAPE = sum_i |y_i - yhat_i| / sum_i |y_i|      pooled over ALL evaluated rows
Returned as a ratio; reports display it as a percentage (x100).
If sum|y| == 0 the metric is undefined: we return NaN (and callers report it) instead of adding
an epsilon that would silently produce a huge, meaningless number.

NSC — the official formula, cost coefficients and normalisation are NOT given in the supplied
problem statement. `stocking_cost_provisional` is OUR configurable stand-in, always labelled
"provisional" in outputs. It must not be presented as the official NSC.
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


def stocking_cost_provisional(y, q, c_u: float = 2.0, c_o: float = 1.0) -> float:
    """PROVISIONAL normalised stocking cost (NOT the official NSC; formula not supplied).

    cost_i = c_u * max(y_i - q_i, 0) + c_o * max(q_i - y_i, 0)
    NSC_prov = sum_i cost_i / sum_i y_i   (cost per unit of realised demand)
    With c_u = c_o = 1 and q = yhat this equals WAPE.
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
    out["nsc_prov_baseline"] = stocking_cost_provisional(y, yhat, c_u, c_o)   # q = yhat
    out["fill_rate_baseline"] = fill_rate(y, yhat)
    if q is not None:
        out["nsc_prov_policy"] = stocking_cost_provisional(y, q, c_u, c_o)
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
