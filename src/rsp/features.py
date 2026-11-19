"""Leakage-safe feature construction.

For a target day t the forecast origin is o = t - h (h = 14). Every outcome-derived feature is
computed from array positions <= o only:

  * lags read Y[:, t-k] with k >= h  (k = 14, 21, 28, 35, 42, 364 calendar days; arrays are one
    column per calendar day, so a lag in columns IS a lag in calendar days)
  * rolling statistics use cumulative sums evaluated at column o+1 (sum of days 0..o), so the
    "shift before rolling" is built in: no rolling window can contain a day after o
  * price uses the last *completed* price week at the origin (M5 weekly prices are 7-day
    averages, so the week containing o is not fully known at o)
  * calendar / event / SNAP values are taken for day t itself (known in advance)
  * static codes come from the product catalogue

No statistic is *fitted* here (no scaler, encoder or imputer is learned): the short-history
fallback is a fixed deterministic rule, so it cannot leak future information.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from .data import M5Data

log = logging.getLogger("rsp.features")

LAGS = [14, 21, 28, 35, 42, 364]
FEATURE_GROUPS: dict[str, list[str]] = {
    "lags": [f"lag_{k}" for k in LAGS],
    "rolling": ["rmean_7", "rmean_28", "rmean_56", "rmean_182", "rstd_28", "rmax_28", "dow_mean_4",
                "trend_7_56", "exp_mean"],
    "intermittency": ["zero_frac_28", "days_since_sale", "hist_len"],
    "hierarchy": ["item_rmean_28", "store_dept_rmean_28"],
    "price": ["price_origin", "price_rel_364", "price_chg_28"],
    "calendar": ["dow", "dom", "month", "weekofyear", "is_weekend"],
    "events": ["ev_religious", "ev_national", "ev_cultural", "ev_sporting", "is_christmas", "snap"],
    "static": ["store_code", "state_code", "cat_code", "dept_code"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
# continuous, outcome/price-derived features: these form the PCA block
NUMERIC_FEATURES = (FEATURE_GROUPS["lags"] + FEATURE_GROUPS["rolling"] + FEATURE_GROUPS["intermittency"]
                    + FEATURE_GROUPS["hierarchy"] + FEATURE_GROUPS["price"])
# nominal/ordinal codes: one-hot encoded for linear/PCA pipelines (fixed vocabularies)
ONEHOT_FEATURES = ["dow", "dom", "month", "weekofyear", "store_code", "state_code", "cat_code", "dept_code"]
BINARY_FEATURES = ["is_weekend", "ev_religious", "ev_national", "ev_cultural", "ev_sporting", "is_christmas", "snap"]
ID_COLS = ["series_idx", "t"]


class FeatureBuilder:
    """Pre-computes cumulative arrays once; builds features for any (rows, target day)."""

    def __init__(self, data: M5Data, horizon: int = 14, rows: np.ndarray | None = None):
        self.h = int(horizon)
        self.rows_global = np.arange(data.S) if rows is None else np.asarray(rows)
        Y = np.asarray(data.Y[self.rows_global], dtype=np.float32)
        self.Y = Y
        S, D = Y.shape
        self.S, self.D = S, D
        valid = ~np.isnan(Y)
        Y0 = np.where(valid, Y, 0.0).astype(np.float32)
        # cumulative arrays, column j holds the total over days 0..j-1
        self.cs = np.zeros((S, D + 1), np.float32)           # exact for integer sums < 2^24
        np.cumsum(Y0, axis=1, out=self.cs[:, 1:])
        self.cs2 = np.zeros((S, D + 1), np.float64)
        np.cumsum(Y0.astype(np.float64) ** 2, axis=1, out=self.cs2[:, 1:])
        self.cc = np.zeros((S, D + 1), np.int16)
        np.cumsum(valid, axis=1, out=self.cc[:, 1:], dtype=np.int16)
        self.cz = np.zeros((S, D + 1), np.int16)
        np.cumsum(valid & (Y0 == 0), axis=1, out=self.cz[:, 1:], dtype=np.int16)
        last = np.where(Y0 > 0, np.arange(D, dtype=np.int16)[None, :], np.int16(-1))
        self.last_sale = np.maximum.accumulate(last, axis=1)
        del Y0, last
        self.price = np.asarray(data.price[self.rows_global], dtype=np.float32)
        # price weeks must be 7-day blocks aligned to day 0 for the completed-week rule
        wk = data.calendar["wm_yr_wk"].to_numpy()
        assert all(len(set(wk[i:i + 7])) == 1 for i in range(0, len(wk) - 6, 7)), "price weeks misaligned"
        cal = data.calendar
        self.cal = {c: cal[c].to_numpy() for c in ["dow", "dom", "month", "weekofyear", "is_weekend",
                                                    "ev_religious", "ev_national", "ev_cultural",
                                                    "ev_sporting", "is_christmas"]}
        self.snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in ("CA", "TX", "WI")])  # state code order
        meta = data.meta.iloc[self.rows_global]
        self.static = {c: meta[c].to_numpy() for c in ["store_code", "state_code", "cat_code", "dept_code"]}
        self.item_grp = pd.factorize(meta["item_id"])[0]
        self.sd_grp = meta["store_code"].to_numpy().astype(np.int32) * 100 + meta["dept_code"].to_numpy()
        self.sd_grp = pd.factorize(self.sd_grp)[0]
        self.n_cal = len(cal)

    # ---------------------------------------------------------------------------------
    def _wsum(self, arr, o, w, rows):
        lo = max(o + 1 - w, 0)
        return arr[rows, o + 1].astype(np.float64) - arr[rows, lo]

    def _group_mean(self, values, groups):
        ok = ~np.isnan(values)
        s = np.bincount(groups[ok], weights=values[ok], minlength=groups.max() + 1)
        n = np.bincount(groups[ok], minlength=groups.max() + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / n
        return m[groups]

    def build_day(self, t: int, rows: np.ndarray | None = None, fallback: bool = True) -> pd.DataFrame:
        """Features for target day t (0-based) for local `rows` (default: all)."""
        h = self.h
        o = t - h
        if o < 0 or o > self.D - 1:
            raise ValueError(f"target idx {t}: origin {o} outside observed history [0, {self.D - 1}]")
        if t >= self.n_cal:
            raise ValueError(f"target idx {t} beyond calendar")
        rows = np.arange(self.S) if rows is None else np.asarray(rows)
        n = len(rows)
        f: dict[str, np.ndarray] = {}
        for k in LAGS:
            # column names follow the project's 14-day convention ("lag_14" = the origin day). For another
            # horizon h (used only by kaggle/make_submission.py) the offsets shift by h-14 so that every
            # lag still lies at or before the origin; for h = 14 this is exactly lag k.
            off = k if k == 364 else k - 14 + h
            assert off >= h
            f[f"lag_{k}"] = self.Y[rows, t - off] if t - off >= 0 else np.full(n, np.nan, np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            cnt = {}
            for w in (7, 28, 56, 182):
                cnt[w] = self._wsum(self.cc, o, w, rows)
                f[f"rmean_{w}"] = self._wsum(self.cs, o, w, rows) / np.where(cnt[w] > 0, cnt[w], np.nan)
            m28 = f["rmean_28"]
            var = self._wsum(self.cs2, o, 28, rows) / np.where(cnt[28] > 0, cnt[28], np.nan) - m28 ** 2
            f["rstd_28"] = np.sqrt(np.clip(var, 0, None))
            lo = max(o - 27, 0)
            win = self.Y[rows, lo:o + 1]
            mx = np.where(np.isnan(win), -1, win).max(1)
            f["rmax_28"] = np.where(mx < 0, np.nan, mx)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns -> NaN (fallback later)
                f["dow_mean_4"] = np.nanmean(np.stack([f["lag_14"], f["lag_21"], f["lag_28"], f["lag_35"]]), 0)
            f["trend_7_56"] = (f["rmean_7"] + 1.0) / (f["rmean_56"] + 1.0)   # recomputed after fallback
            hist = self.cc[rows, o + 1].astype(np.float64)
            f["exp_mean"] = self.cs[rows, o + 1] / np.where(hist > 0, hist, np.nan)
            f["zero_frac_28"] = self._wsum(self.cz, o, 28, rows) / np.where(cnt[28] > 0, cnt[28], np.nan)
            ls = self.last_sale[rows, o].astype(np.float64)
            f["days_since_sale"] = np.where(ls >= 0, o - ls, hist)   # never sold -> days listed so far
            f["hist_len"] = hist
            all_m28 = self._wsum(self.cs, o, 28, slice(None)) / np.where(
                (c := self._wsum(self.cc, o, 28, slice(None))) > 0, c, np.nan)
            f["item_rmean_28"] = self._group_mean(all_m28, self.item_grp)[rows]
            f["store_dept_rmean_28"] = self._group_mean(all_m28, self.sd_grp)[rows]
            # price: last fully completed price week at origin o (weeks are aligned 7-day blocks)
            pw = 7 * ((o + 1) // 7 - 1)
            p_now = self.price[rows, pw] if pw >= 0 else np.full(n, np.nan, np.float32)
            p_4w = self.price[rows, pw - 28] if pw - 28 >= 0 else np.full(n, np.nan, np.float32)
            plo = max(pw - 363, 0)
            pwin = self.price[rows, plo:pw + 1:7] if pw >= 0 else np.full((n, 1), np.nan, np.float32)
            pcount = (~np.isnan(pwin)).sum(1)
            pmean = np.where(pcount > 0, np.nansum(pwin, 1) / np.maximum(pcount, 1), np.nan)
            f["price_origin"] = p_now
            f["price_rel_364"] = p_now / pmean
            f["price_chg_28"] = p_now / p_4w
        for c, arr in self.cal.items():
            f[c] = np.full(n, arr[t], dtype=np.float32)
        f["snap"] = self.snap[self.static["state_code"][rows], t]
        for c, arr in self.static.items():
            f[c] = arr[rows]
        df = pd.DataFrame({c: np.asarray(f[c], dtype=np.float32) for c in ALL_FEATURES})
        df.insert(0, "t", np.int32(t))
        df.insert(0, "series_idx", self.rows_global[rows].astype(np.int32))
        if fallback:
            df = apply_fallback(df)
        return df

    def build(self, pairs: dict[int, np.ndarray] | None = None, days=None, rows_mask=None,
              fallback: bool = True) -> pd.DataFrame:
        """Either pairs={t: local_rows} or days=[...] with optional boolean rows_mask (also requires
        Y[:, t] valid, i.e. only rows with an observable target are produced)."""
        parts = []
        if pairs is not None:
            for t in sorted(pairs):
                parts.append(self.build_day(int(t), pairs[t], fallback))
        else:
            for t in days:
                ok = ~np.isnan(self.Y[:, t]) if t < self.D else np.ones(self.S, bool)
                if rows_mask is not None:
                    ok &= rows_mask
                parts.append(self.build_day(int(t), np.flatnonzero(ok), fallback))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ID_COLS + ALL_FEATURES)

    def target(self, df: pd.DataFrame) -> np.ndarray:
        local = np.searchsorted(self.rows_global, df["series_idx"].to_numpy())
        return self.Y[local, df["t"].to_numpy()]


def fallback_flags(df: pd.DataFrame) -> dict:
    """How often the short-history fallback was needed (computed before/independent of filling)."""
    h = df["hist_len"].to_numpy()
    return {"rows": int(len(df)),
            "no_history_at_origin": int((h == 0).sum()),
            "history_lt_28_days": int((h < 28).sum()),
            "history_lt_364_days(lag_364 imputed)": int((h < 364).sum())}


def apply_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, leakage-safe imputation (no fitted statistics).

    Missing lag / rolling value (window before launch) -> the series' expanding mean at origin;
    no history at all -> 0 (hist_len = 0 tells the model this happened)."""
    exp = df["exp_mean"].fillna(0.0)
    df["exp_mean"] = exp
    for c in FEATURE_GROUPS["lags"] + ["rmean_7", "rmean_28", "rmean_56", "rmean_182", "rmax_28", "dow_mean_4"]:
        df[c] = df[c].fillna(exp)
    df["rstd_28"] = df["rstd_28"].fillna(0.0)
    df["zero_frac_28"] = df["zero_frac_28"].fillna(0.0)
    df["trend_7_56"] = ((df["rmean_7"] + 1.0) / (df["rmean_56"] + 1.0)).astype(np.float32)
    df["item_rmean_28"] = df["item_rmean_28"].fillna(0.0)
    df["store_dept_rmean_28"] = df["store_dept_rmean_28"].fillna(0.0)
    df["price_origin"] = df["price_origin"].fillna(0.0)
    df["price_rel_364"] = df["price_rel_364"].fillna(1.0)
    df["price_chg_28"] = df["price_chg_28"].fillna(1.0)
    return df


# --------------------------------------------------------------------------------------
# Row selection
# --------------------------------------------------------------------------------------
def sample_training_pairs(data: M5Data, cutoff_idx: int, window_days: int, n_rows: int, seed: int,
                          horizon: int = 14) -> dict[int, np.ndarray]:
    """Seeded uniform sample of valid (series, target day) pairs with target day in
    [cutoff - window + 1, cutoff]. Only targets <= cutoff are used (cutoff = first origin of the
    window being forecast), so training labels never come from after the information cutoff."""
    a = max(cutoff_idx - window_days + 1, horizon)
    b = cutoff_idx
    valid = ~np.isnan(np.asarray(data.Y[:, a:b + 1]))
    flat = np.flatnonzero(valid.ravel())
    rng = np.random.default_rng(seed)
    n = min(n_rows, len(flat))
    pick = np.sort(rng.choice(flat, size=n, replace=False))
    s, d = np.divmod(pick, valid.shape[1])
    t = d + a
    out: dict[int, np.ndarray] = {}
    for tt in np.unique(t):
        out[int(tt)] = s[t == tt]
    return out


def window_days(data: M5Data, window: str) -> range:
    w = data.split[window]
    return range(w["start_idx"], w["end_idx"] + 1)
