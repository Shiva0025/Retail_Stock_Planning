"""Data loading, schema validation, global calendar and the chronological split.

Storage layout (artifacts/<run>/data):
  Y.npy        float32 [S, D]     units sold; NaN = not observed (item not yet listed in the store)
  price.npy    float32 [S, Dcal]  daily sell price (weekly price broadcast to days); NaN = not listed
  meta.parquet                    one row per series (static attributes + integer codes)
  calendar.parquet                one row per calendar day (Dcal >= D; extra days are future days)
  split.json                      exact split indices/dates, n_test, exclusions

All day indices in the code are 0-based (`idx`); the raw column d_k corresponds to idx = k - 1.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_json, save_json, update_run_status

log = logging.getLogger("rsp.data")

STATIC_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_TYPES = ["Religious", "National", "Cultural", "Sporting"]


def _sha256(path: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Preparation (raw CSV -> validated arrays)
# --------------------------------------------------------------------------------------
def build_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    """Known-in-advance calendar features for every calendar day (incl. future days)."""
    out = pd.DataFrame({"idx": np.arange(len(cal), dtype=np.int32)})
    dates = pd.to_datetime(cal["date"])
    out["date"] = dates.values
    out["d"] = cal["d"].values
    out["wm_yr_wk"] = cal["wm_yr_wk"].values
    out["dow"] = dates.dt.day_of_week.astype(np.int8).values          # 0 = Monday
    out["dom"] = dates.dt.day.astype(np.int8).values
    out["month"] = dates.dt.month.astype(np.int8).values
    out["year"] = dates.dt.year.astype(np.int16).values
    out["weekofyear"] = dates.dt.isocalendar().week.astype(np.int8).values
    out["is_weekend"] = (out["dow"] >= 5).astype(np.int8)
    for et in EVENT_TYPES:
        out[f"ev_{et.lower()}"] = ((cal["event_type_1"] == et) | (cal["event_type_2"] == et)).astype(np.int8).values
    out["event_name"] = cal["event_name_1"].fillna("").values
    out["is_christmas"] = (cal["event_name_1"] == "Christmas").astype(np.int8).values
    for st in ("CA", "TX", "WI"):
        out[f"snap_{st}"] = cal[f"snap_{st}"].astype(np.int8).values
    return out


def prepare(cfg: Config) -> dict:
    """Read raw CSVs, validate schema, build compact arrays and the split. Idempotent."""
    raw = cfg.path("data_dir")
    f_sales, f_cal, f_price = raw / "sales_train_evaluation.csv", raw / "calendar.csv", raw / "sell_prices.csv"
    log.info("reading raw CSVs from %s", raw)
    sales = pd.read_csv(f_sales)
    cal = pd.read_csv(f_cal)
    prices = pd.read_csv(f_price, dtype={"store_id": "category", "item_id": "category"})

    checks: dict = {}
    dcols = [c for c in sales.columns if c.startswith("d_")]
    checks["n_series_raw"] = len(sales)
    checks["n_day_columns"] = len(dcols)
    checks["day_columns_consecutive"] = dcols == [f"d_{i}" for i in range(1, len(dcols) + 1)]
    checks["series_id_unique"] = bool(sales["id"].is_unique)
    checks["item_store_unique"] = int(sales.duplicated(["item_id", "store_id"]).sum()) == 0
    checks["static_cols_no_missing"] = int(sales[STATIC_COLS].isna().sum().sum()) == 0
    dates = pd.to_datetime(cal["date"])
    checks["calendar_contiguous_daily"] = bool((dates.diff().dropna() == pd.Timedelta(days=1)).all())
    checks["calendar_d_matches_sales_columns"] = list(cal["d"].iloc[: len(dcols)]) == dcols
    Ymat = sales[dcols].to_numpy(np.float32)
    checks["sales_missing_cells"] = int(np.isnan(Ymat).sum())
    checks["sales_negative_cells"] = int((Ymat < 0).sum())
    checks["sales_non_integer_cells"] = int((Ymat != np.round(Ymat)).sum())
    checks["price_key_unique"] = int(prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).sum()) == 0
    checks["price_missing_or_nonpositive"] = int((prices["sell_price"].isna() | (prices["sell_price"] <= 0)).sum())

    # ---- optional seeded subset (smoke tests only; chosen without looking at sales) ----
    S_all = len(sales)
    if cfg.get("series_subset"):
        rng = np.random.default_rng(cfg.seed)
        keep = np.sort(rng.choice(S_all, size=int(cfg.series_subset), replace=False))
        sales = sales.iloc[keep].reset_index(drop=True)
        Ymat = Ymat[keep]
        log.info("SMOKE subset: %d of %d series", len(keep), S_all)

    # ---- daily price matrix (broadcast weekly price to its 7 days) ----
    weeks = cal["wm_yr_wk"].to_numpy()
    uw = np.unique(weeks)
    wpos = pd.Series(np.arange(len(uw)), index=uw)
    key = sales["item_id"] + "|" + sales["store_id"]
    kpos = pd.Series(np.arange(len(sales)), index=key.values)
    pk = prices["item_id"].astype(str) + "|" + prices["store_id"].astype(str)
    sel = pk.isin(kpos.index)
    W = np.full((len(sales), len(uw)), np.nan, np.float32)
    W[kpos[pk[sel]].to_numpy(), wpos[prices.loc[sel, "wm_yr_wk"]].to_numpy()] = prices.loc[sel, "sell_price"].to_numpy()
    price = W[:, wpos[weeks].to_numpy()]                         # [S, Dcal]

    D = len(dcols)
    listed = ~np.isnan(price[:, :D])
    # validity: an observation exists from the item's first price week onwards
    has_any = listed.any(1)
    first = np.where(has_any, listed.argmax(1), D).astype(np.int32)
    after_launch = np.arange(D)[None, :] >= first[:, None]
    checks["series_without_any_price"] = int((~has_any).sum())
    checks["unlisted_days_after_launch"] = int((after_launch & ~listed).sum())
    checks["units_sold_on_unlisted_days"] = float(np.nansum(np.where(listed, 0, Ymat)))
    checks["cells_before_launch_marked_missing"] = int((~after_launch).sum())
    Y = np.where(after_launch, Ymat, np.nan).astype(np.float32)
    checks["valid_observations"] = int(after_launch.sum())
    checks["zero_fraction_valid"] = float((Y[after_launch] == 0).mean())
    checks["series_date_keys_unique"] = checks["series_id_unique"] and checks["day_columns_consecutive"]

    meta = sales[["id"] + STATIC_COLS].copy()
    meta.insert(0, "series_idx", np.arange(len(meta), dtype=np.int32))
    meta["first_valid_idx"] = first
    for c in ("dept_id", "cat_id", "store_id", "state_id"):
        # codes come from the fixed product catalogue (sorted labels), not from outcomes
        meta[c.replace("_id", "_code")] = pd.Categorical(meta[c], categories=sorted(meta[c].unique())).codes.astype(np.int8)

    calendar = build_calendar(cal)
    split = make_split(D, cfg, calendar, Y, meta)

    out = cfg.data_out
    np.save(out / "Y.npy", Y)
    np.save(out / "price.npy", price)
    meta.to_parquet(out / "meta.parquet", index=False)
    calendar.to_parquet(out / "calendar.parquet", index=False)
    save_json(split, out / "split.json")

    checks["data_files_sha256"] = {p.name: _sha256(p) for p in (f_sales, f_cal, f_price)}
    checks["n_series_used"] = len(meta)
    checks["D"] = D
    checks["calendar_days_total"] = len(calendar)
    checks["all_passed"] = all(checks[k] for k in (
        "day_columns_consecutive", "series_id_unique", "item_store_unique", "calendar_contiguous_daily",
        "calendar_d_matches_sales_columns", "price_key_unique", "series_date_keys_unique")) and \
        checks["sales_missing_cells"] == 0 and checks["sales_negative_cells"] == 0 and \
        checks["units_sold_on_unlisted_days"] == 0
    save_json(checks, cfg.results / "data_validation.json")
    update_run_status(cfg, "prepare", "ok", D=D, n_series=len(meta), checks_passed=checks["all_passed"])
    log.info("data validation all_passed=%s", checks["all_passed"])
    return checks


def make_split(D: int, cfg: Config, calendar: pd.DataFrame, Y: np.ndarray, meta: pd.DataFrame) -> dict:
    h = int(cfg.horizon)
    n_test = int(round(cfg.test_frac * D))          # round-half-to-even; 194.1 -> 194 (no tie)
    test_start = D - n_test
    n_val = int(cfg.val_days or n_test)
    val_start = test_start - n_val
    date = lambda i: str(pd.Timestamp(calendar["date"].iloc[i]).date())  # noqa: E731

    valid = ~np.isnan(Y)
    dev_valid = valid[:, :test_start].any(1)
    train_valid_for_val = valid[:, :val_start].any(1)   # mirrors the official test rule
    excl = meta.loc[~dev_valid, ["id", "first_valid_idx"]].copy()
    excl["first_valid_date"] = [date(i) if i < D else None for i in excl["first_valid_idx"]]
    excl["reason"] = "no valid development observation (first listed inside the test window)"
    split = {
        "D": D, "n_test": n_test, "rounding": "Python round() (half-to-even); 0.10*D=%.1f" % (cfg.test_frac * D),
        "horizon": h,
        "first_date": date(0), "last_date": date(D - 1),
        "train": {"start_idx": 0, "start_date": date(0), "end_idx": val_start - 1, "end_date": date(val_start - 1)},
        "validation": {"start_idx": val_start, "end_idx": test_start - 1, "n_days": n_val,
                       "start_date": date(val_start), "end_date": date(test_start - 1),
                       "first_origin_idx": val_start - h, "first_origin_date": date(val_start - h),
                       "fit_target_cutoff_idx": val_start - h, "fit_target_cutoff_date": date(val_start - h)},
        "test": {"start_idx": test_start, "end_idx": D - 1, "n_days": n_test,
                 "start_date": date(test_start), "end_date": date(D - 1),
                 "first_origin_idx": test_start - h, "first_origin_date": date(test_start - h),
                 "fit_target_cutoff_idx": test_start - h, "fit_target_cutoff_date": date(test_start - h)},
        "future": {"start_idx": D, "end_idx": D + h - 1, "start_date": date(D), "end_date": date(D + h - 1),
                   "note": "genuine forecasts: origin <= last observed day, no actuals exist"},
        "n_series": int(len(meta)),
        "test_eligible_series": int(dev_valid.sum()),
        "test_excluded_series": int((~dev_valid).sum()),
        "test_eligible_rows": int(valid[dev_valid, test_start:].sum()),
        "test_valid_rows_all_series": int(valid[:, test_start:].sum()),
        "val_eligible_series": int(train_valid_for_val.sum()),
        "val_eligible_rows": int(valid[train_valid_for_val, val_start:test_start].sum()),
        "excluded_test_series": excl.drop(columns="first_valid_idx").to_dict("records"),
        "eligibility_rule": "series with >=1 valid (listed) observation before the window start; "
                            "rows = all listed days of those series inside the window",
    }
    return split


# --------------------------------------------------------------------------------------
# Loading prepared arrays
# --------------------------------------------------------------------------------------
@dataclass
class M5Data:
    Y: np.ndarray            # [S, D] float32, NaN = unobserved
    price: np.ndarray        # [S, Dcal] float32
    meta: pd.DataFrame
    calendar: pd.DataFrame
    split: dict

    @property
    def S(self):
        return self.Y.shape[0]

    @property
    def D(self):
        return self.Y.shape[1]

    def date(self, idx: int) -> pd.Timestamp:
        return pd.Timestamp(self.calendar["date"].iloc[idx])

    def idx_of(self, date) -> int:
        d = pd.Timestamp(date)
        return int((d - self.date(0)).days)

    def eligible_series(self, window: str) -> np.ndarray:
        """Official rule: series with >= 1 valid observation before the window starts."""
        return (~np.isnan(self.Y[:, : self.split[window]["start_idx"]])).any(1)


def load_data(cfg: Config, mmap: bool = False) -> M5Data:
    d = cfg.data_out
    if not (d / "Y.npy").exists():
        raise FileNotFoundError(f"prepared data missing in {d}; run: python -m rsp.cli prepare --config ...")
    mode = "r" if mmap else None
    return M5Data(
        Y=np.load(d / "Y.npy", mmap_mode=mode),
        price=np.load(d / "price.npy", mmap_mode=mode),
        meta=pd.read_parquet(d / "meta.parquet"),
        calendar=pd.read_parquet(d / "calendar.parquet"),
        split=load_json(d / "split.json"),
    )
