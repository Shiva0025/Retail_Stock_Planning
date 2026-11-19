"""On-demand inference with the FROZEN final models (used by the UI; never trains).

For a series and target date t, the forecast origin is t-14. We build features from a small
subset of series — the series' item group (same item, all stores) and store-department group —
which is exactly the information the hierarchy features need, so the result is identical to the
full-batch pipeline (verified in tests/test_forecast.py).

Supported target dates:
  * test window      -> "historical backtest": out-of-sample for the frozen models (trained on
                        targets <= T-14); the actual is shown for comparison
  * the 14 days after the last observed date -> "genuine future forecast": no actual exists
Other dates are rejected: earlier dates fall inside the models' training period (in-sample) and
later dates would need sales we do not have at origin.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import models as M
from .config import Config, load_json
from .data import load_data
from .features import ALL_FEATURES, FeatureBuilder
from .policy import q_safety


class ForecastError(ValueError):
    pass


@dataclass
class ForecastResult:
    series_id: str
    model: str
    target_date: pd.Timestamp
    forecast_origin: pd.Timestamp
    information_cutoff: str
    mode: str
    y_hat: float
    q_baseline: float
    q_policy: float
    k_policy: float
    actual: float | None
    features: dict
    notes: list


class Forecaster:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.data = load_data(cfg, mmap=True)
        spec_p = cfg.results / "frozen_spec.json"
        if not spec_p.exists():
            raise FileNotFoundError("frozen_spec.json missing — run the pipeline (freeze/final) first")
        self.spec = load_json(spec_p)
        self.h = int(self.spec["horizon"])
        self._models: dict = {}
        sp = self.data.split
        self.first_idx = sp["test"]["start_idx"]
        self.last_idx = sp["future"]["end_idx"]
        self.id_to_idx = pd.Series(self.data.meta["series_idx"].to_numpy(), index=self.data.meta["id"].to_numpy())

    def supported_dates(self):
        return self.data.date(self.first_idx), self.data.date(self.last_idx)

    def model(self, name: str):
        if name in M.BASELINES:
            return None
        if name not in self._models:
            p = self.cfg.models_out / "final" / f"{name}.joblib"
            if not p.exists():
                raise ForecastError(f"model artifact missing: {p}")
            self._models[name] = joblib.load(p)
        return self._models[name]

    def group_rows(self, s: int) -> np.ndarray:
        meta = self.data.meta
        r = meta.iloc[s]
        m = (meta["item_id"] == r["item_id"]) | ((meta["store_id"] == r["store_id"]) & (meta["dept_id"] == r["dept_id"]))
        return np.flatnonzero(m.to_numpy())

    def forecast(self, series_id: str, target_date, model: str) -> ForecastResult:
        if series_id not in self.id_to_idx.index:
            raise ForecastError(f"unknown series {series_id}")
        s = int(self.id_to_idx[series_id])
        t = self.data.idx_of(target_date)
        if t < self.first_idx or t > self.last_idx:
            a, b = self.supported_dates()
            raise ForecastError(f"unsupported target date {pd.Timestamp(target_date).date()}: supported range is "
                                f"{a.date()} .. {b.date()} (test-window backtests + 14-day future forecasts)")
        o = t - self.h
        notes = []
        first = int(self.data.meta.iloc[s]["first_valid_idx"])
        if first > o:
            notes.append("insufficient history: item not listed at the forecast origin — deterministic fallback "
                         "(all history features = 0) is used; treat this forecast as low-confidence")
        if t < self.data.D and np.isnan(self.data.Y[s, t]):
            notes.append("no observable actual on the target date (item not yet listed)")
        rows = self.group_rows(s)
        fb = FeatureBuilder(self.data, self.h, rows=rows)
        local = int(np.flatnonzero(rows == s)[0])
        df = fb.build_day(t, np.array([local]))
        X = np.ascontiguousarray(df[ALL_FEATURES].to_numpy(np.float32))
        if model in M.BASELINES:
            yhat = float(M.baseline_predict(model, X, ALL_FEATURES)[0])
        else:
            yhat = float(M.predict(self.model(model), X)[0])
        k = float(self.spec["policy"]["k_by_model"][model])
        qp = float(q_safety(np.array([yhat]), df["rstd_28"].to_numpy(), k)[0])
        actual = None
        if t < self.data.D and not np.isnan(self.data.Y[s, t]):
            actual = float(self.data.Y[s, t])
        mode = "historical backtest (out-of-sample, actual known)" if t < self.data.D else \
            "genuine future forecast (no actual available)"
        if df["hist_len"].iloc[0] < 28 and not notes:
            notes.append(f"short history at origin ({int(df['hist_len'].iloc[0])} days): fallback imputation used")
        return ForecastResult(series_id=series_id, model=model, target_date=self.data.date(t),
                              forecast_origin=self.data.date(o),
                              information_cutoff=f"end of {self.data.date(o).date()} (sales up to and including this day)",
                              mode=mode, y_hat=yhat, q_baseline=yhat, q_policy=qp, k_policy=k, actual=actual,
                              features=df[ALL_FEATURES].iloc[0].to_dict(), notes=notes)
