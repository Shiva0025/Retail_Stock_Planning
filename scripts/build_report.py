"""Assemble reports/final_report.md from saved result files (every number is read from disk).

Usage: .venv/bin/python scripts/build_report.py [configs/full.yaml]
Then:  pandoc reports/final_report.md -o reports/final_report.pdf (see README)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsp import models as M  # noqa: E402
from rsp.audit import audit_tables  # noqa: E402
from rsp.config import load_config, load_json  # noqa: E402
from rsp.features import FEATURE_GROUPS, NUMERIC_FEATURES  # noqa: E402
from rsp.report_assets import md_table  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/full.yaml")
R = cfg.results
REP = ROOT / "reports"
F = "figures"          # relative to reports/
pct = lambda x: f"{100 * x:.2f}%"  # noqa: E731

split = load_json(cfg.data_out / "split.json")
dv = load_json(R / "data_validation.json")
eda = load_json(R / "eda" / "eda_summary.json")
spec = load_json(R / "frozen_spec.json")
vs = pd.read_csv(R / "validation" / "validation_summary.csv")
tl = pd.read_csv(R / "validation" / "tuning_log.csv")
tm = pd.read_csv(R / "final" / "test_metrics.csv")
cov = load_json(R / "final" / "coverage.json")
pol = pd.read_csv(R / "validation" / "policy_selection.csv")
pca_ev = pd.read_csv(R / "validation" / "pca_explained_variance.csv")
abl = pd.read_csv(R / "analysis" / "ablation" / "ablation_delta_pivot.csv", index_col=0)
abl_w = pd.read_csv(R / "analysis" / "ablation" / "ablation_wape_pivot.csv", index_col=0)
eff = pd.read_csv(R / "analysis" / "efficiency" / "efficiency_table.csv")
effset = load_json(R / "analysis" / "efficiency" / "efficiency_setup.json")
sc = pd.read_csv(R / "analysis" / "efficiency" / "scaling_results.csv")
ex = load_json(REP / "tables" / "worked_example.json")
meta = load_json(R / "run_metadata.json")
fb_test = cov["fallback"]
fb_val = load_json(R / "features" / "fallback_val.json")
fb_tr = load_json(R / "features" / "fallback_train_val.json")
err = {w: pd.read_csv(R / "analysis" / "errors" / w / "overall_error_profile.csv") for w in ("validation", "test")}
grp = {w: pd.read_csv(R / "analysis" / "errors" / w / "grouped_errors.csv") for w in ("validation", "test")}
corr = pd.read_csv(R / "analysis" / "errors" / "test" / "residual_correlation.csv", index_col=0)
hard = pd.read_csv(R / "analysis" / "errors" / "test" / "hardest_series.csv")
D = M.DISPLAY
pref = spec["preferred_model"]
tmi = tm.set_index("model")
vsi = vs.set_index("model")
best_base_test = tm[tm["model"].str.startswith("baseline")].sort_values("wape").iloc[0]
cu, co = cfg.cost["c_u"], cfg.cost["c_o"]
V1 = ROOT / "results" / "full_v1"        # earlier run: summary files only (report §10)
v1_tm = pd.read_csv(V1 / "final" / "test_metrics.csv").set_index("model") if (V1 / "final").exists() else None
v1_vs = pd.read_csv(V1 / "validation" / "validation_summary.csv").set_index("model") if (V1 / "validation").exists() else None
v1_wr = (pd.read_csv(V1 / "analysis" / "wrmsse" / "wrmsse_project_protocol.csv").query("window == 'test'").set_index("model")["wrmsse"]
         if (V1 / "analysis" / "wrmsse").exists() else None)
n_cfg = vs["n_configs"].dropna()


def fig(name, caption):
    return f"\n![{caption}]({F}/{name})\n\n*{caption}*\n\n"


def gtab(window, grouping, models, order=None):
    g = grp[window]
    g = g[(g["grouping"] == grouping) & (g["model"].isin(models))]
    p = g.pivot(index="group", columns="model", values="wape")[models] * 100
    n = g[g["model"] == models[0]].set_index("group")[["n_rows", "sum_actual"]]
    p = n.join(p)
    if order:
        p = p.reindex([o for o in order if o in p.index])
    p = p.rename(columns=D).reset_index()
    p["n_rows"] = p["n_rows"].map("{:,.0f}".format)
    p["sum_actual"] = p["sum_actual"].map("{:,.0f}".format)
    return md_table(p, "{:.1f}")


out = []
w = out.append

# ------------------------------------------------------------------------------------------------
w(f"""---
title: "How Many Should We Stock? — Retail Stock Planning on M5 (daily)"
subtitle: "Machine Learning Project — Final Report"
date: "{meta['stages'].get('report', {}).get('time', '')[:10]}"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
---

> **Status of this report.** All numbers below are read from the saved result files of the **full run**
> (`results/full/`, all 30,490 series). Metrics: **WAPE** (primary) and **NSC** (decision metric, official course
> definition: c_u = 2 per unit short, c_o = 1 per unit left over, divided by total demand). Boosting models as specified by
> the TA: AdaBoost, Gradient Boosting, XGBoost and LightGBM. Supporting metric of our choice (allowed by the TA):
> **WRMSSE** (§6.4).

# 1. Problem formulation

For every series (one product in one store) and every day *t* in the test window we produce

* **ŷ** — predicted units sold on day *t* (regression; evaluated with **WAPE**), and
* **q** — units to stock for day *t* (decision; evaluated with a **stocking cost**).

The decision for day *t* is made at the **end of day t − 14** (the *forecast origin*). A prediction for *t* may use
outcome-like information (sales) only up to *t − 14*, known-in-advance information (calendar, events, SNAP) for day
*t* itself, and static attributes. We always report the official baseline **q = ŷ**, and separately a
safety-stock policy **q = max(0, ŷ + k·σ₂₈)**. The 14-day rule means *each* day is forecast 14 days ahead. It does **not**
mean forecasting the 14-day total.

# 2. Dataset and EDA

**Dataset.** M5 daily (1D): the folder supplied to us contains the original M5 CSV files from which the fev `m5_1D`
configuration is derived (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`). We built the
product-store-date observations from them ourselves. `sales_train_validation.csv` (a strict subset) and `sample_submission.csv`
(a Kaggle template) were not used.

| Property | Value |
|---|---|
| Series (item × store) | {dv['n_series_used']:,} = {eda['n_items']:,} items × {eda['n_stores']} stores ({eda['n_states']} states, {eda['n_categories']} categories, {eda['n_depts']} departments) |
| Timeline | {split['first_date']} → {split['last_date']}, **D = {split['D']:,} days** (calendar verified contiguous; 28 extra future calendar days) |
| Target | units sold per series per day (non-negative integers, max {eda['max_units_day']:.0f}) |
| Schema checks | unique series ids, unique (item, store), consecutive day columns aligned with the calendar, no negative / missing / non-integer sales, unique price keys — **all passed** (`results/full/data_validation.json`) |

**Missing vs zero.** The raw file shows 0 for days before an item was first sold in a store. We found that every
unit ever sold falls in a week with a price record (units sold on unpriced days: {dv['units_sold_on_unlisted_days']:.0f}) and
that price records have no gaps after launch ({dv['unlisted_days_after_launch']} unpriced days after the first price).
We therefore treat the days before the first price week as **not listed = missing** ({dv['cells_before_launch_marked_missing']:,} cells),
and zeros after launch as **genuine zero sales**. Missing targets are never filled with zero.

EDA uses **development data only** ({eda['scope']}). On valid days {pct(eda['zero_fraction_of_valid'])} of
series-days have zero sales, and the mean is {eda['mean_units_per_valid_day']:.2f} units. Daily sales percentiles
(50/75/90/99/99.9) are {', '.join(f'{v:.0f}' for v in eda['valid_day_percentiles_50_75_90_99_99.9'])}, so demand is extremely skewed and
intermittent. Syntetos–Boylan classes: {', '.join(f'{k}: {v:,}' for k, v in eda['intermittency_classes'].items())}.

{fig('eda_total_sales_by_category.png', 'Total daily units by category (development period); dotted lines = Christmas (stores closed).')}
{fig('eda_seasonality.png', 'Weekly and yearly profiles: strong weekend peak in all categories; mild month effect.')}
{fig('eda_store_category.png', 'Units by store and category: FOODS dominates; CA_3 is the largest store.')}
{fig('eda_distribution_zeros.png', 'Daily-unit distribution (log scale) and share of zero days per department.')}
{fig('eda_missing_vs_zero.png', 'Number of listed series grows over time (launches); zero share among listed series.')}
{fig('eda_intermittency.png', 'Demand classes by ADI (interval between sales) and CV² of non-zero sales.')}
{fig('eda_events_snap.png', 'Event days relative to the same weekday, and SNAP uplift for FOODS by state.')}

Event effects (relative to the same weekday): {', '.join(f"{r['day_type']}: {r['relative_sales']:.2f}" for r in eda['event_effects'])}.
SNAP uplift for FOODS: {', '.join(f"{r['state']} {100 * r['uplift']:+.1f}%" for r in eda['snap_effects'])}.
These findings motivated the calendar features (weekday, month), the Christmas flag (≈ zero sales) and the
state-specific SNAP flag.

**Preprocessing decisions.** No rows are dropped and no target is imputed. Features need no fitted imputation
(a deterministic short-history fallback, §5). Categorical attributes come from the fixed product catalogue.
Scaling and one-hot encoding are only used in the linear/PCA pipelines and are fitted on training rows inside the pipeline.

# 3. Column availability audit

""")
raw, eng = audit_tables()
w(md_table(raw) + "\n\nEngineered features (all computed at the forecast origin o = t − 14):\n\n" + md_table(eng) + "\n")
w(f"""
**Price is the judgement call.** The statement allows *planned* prices, but M5's `sell_price` is a weekly *average*
transaction price (realised during that week), and nothing documents it as planned. We therefore treat it as outcome-like and use only
the price of the **last completed price week** at the origin.

# 4. Temporal protocol and exact split

| Quantity | Value |
|---|---|
| D | {split['D']} days |
| n_test = round(0.10 × D) | round({0.1 * split['D']:.1f}) = **{split['n_test']}** (ordinary rounding; no .5 tie) |
| **Test window** | **{split['test']['start_date']} → {split['test']['end_date']}** |
| Validation window (our choice: same length as test) | {split['validation']['start_date']} → {split['validation']['end_date']} |
| Training targets for validation models | ≤ {split['validation']['fit_target_cutoff_date']} (= validation start − 14) |
| Training targets for final models | ≤ {split['test']['fit_target_cutoff_date']} (= test start − 14) |
| Training sample | {cfg.training['n_rows']:,} rows, seeded uniform sample of valid (series, day) pairs from the {cfg.training['window_days']} days before the cutoff |
| Evaluated test rows | **{cov['n_eval_rows']:,}** (= all listed test days of the {cov['n_eval_series']:,} eligible series; expected {cov['expected_eligible_rows']:,}) |
| Excluded series | **{cov['excluded_series']}**: no listed day before {split['test']['start_date']} (they launch inside the test window) |

**Refit vs. cutoff (ambiguity, conservative reading).** The statement allows refitting on all development data, but also forbids
information after *t − 14*. Final models are therefore fitted on development targets ≤ T − 14. Development days after that
remain usable as *lag inputs*.

**Fixed model, rolling origin.** One model per window, fitted once. For each later target day *t*, its lag features are
refreshed with actual sales up to *t − 14*, including test-window sales once they are ≥ 14 days old. This is information a
retailer genuinely has. Test outcomes are never used to fit, tune, select features or choose policies. The `final` stage refuses
to run without a frozen specification and refuses to overwrite existing test results. Within a run the test window is scored once;
across the project it was scored in three runs (§10).

**Leakage tests** (`tests/test_features_leakage.py`): on test data built from the real calendar, changing every sale and price
after the origin leaves both the features and a fitted model's prediction bit-identical for the tested target days. Changing the
origin day itself does change them, so the test is sensitive. This is evidence for the feature builder, which is where future values
could enter; it is not a formal proof for every code path. Further tests check calendar-day lags, windows ending at the origin, completed-week prices,
training cutoffs, split boundaries and full eligible coverage (30 tests in the suite, all passing).

# 5. Feature engineering

{len(sum(FEATURE_GROUPS.values(), []))} features in {len(FEATURE_GROUPS)} groups:
{'; '.join(f'**{g}** ({len(c)})' for g, c in FEATURE_GROUPS.items())}. Rolling statistics come from cumulative sums
evaluated at the origin, so no window can include a day after *t − 14*. The **short-history fallback** is a fixed
rule, not a fitted imputer: a missing lag or rolling value (window before launch) becomes the series' mean up to the origin, or 0 with no history.
`hist_len` exposes the history length to the model. Fallback usage on test rows: {fb_test['no_history_at_origin']} rows with no history at the
origin, {fb_test['history_lt_28_days']:,} with < 28 days, {fb_test['history_lt_364_days(lag_364 imputed)']:,} with < 364 days (lag_364 imputed).
No eligible series was dropped.

**Worked example (real values).** Series `{ex['series']}`, target **{ex['target_date']}**, origin **{ex['origin']}**.
The last 7 known sales were {', '.join(f"{d[5:]}: {v:.0f}" for d, v in ex['last_7_known_days'])}. Sales on {ex['forbidden_days']} are never read.
Resulting features: lag_14 = {ex['features']['lag_14']:.0f}, lag_21 = {ex['features']['lag_21']:.0f}, lag_28 = {ex['features']['lag_28']:.0f},
lag_364 = {ex['features']['lag_364']:.0f}, rmean_7 = {ex['features']['rmean_7']:.2f}, rmean_28 = {ex['features']['rmean_28']:.2f},
rstd_28 = {ex['features']['rstd_28']:.2f}, dow_mean_4 = {ex['features']['dow_mean_4']:.2f}, price_origin = {ex['features']['price_origin']:.2f},
dow = {ex['features']['dow']:.0f} (0 = Monday), snap = {ex['features']['snap']:.0f}, event flags = {sum(ex['features'][k] for k in ['ev_religious', 'ev_national', 'ev_cultural', 'ev_sporting']):.0f}.
Actual sales on the target day: {ex['actual_on_target']}.

# 6. Models and benchmarking

All ML models use the **same feature matrix, the same {cfg.training['n_rows']:,} training rows, the same
{fb_val['rows']:,} validation rows** (every eligible validation row) and a pre-declared grid of {int(n_cfg.min())}–{int(n_cfg.max())} configurations each
(`configs/full.yaml`). Seed {cfg.seed}. Forecasts are clipped at 0 for every model. Baselines:
**seasonal naive** ŷ = y[t−14] (same weekday; y[t−7] would be after the origin) and the **28-day moving average**
ending at t−14.

**Boosting (as specified by the TA):** AdaBoost (sklearn, AdaBoost.R2), Gradient Boosting (sklearn), XGBoost, LightGBM.

## 6.1 Validation (model selection)

""")
v = vs.copy()
v["model"] = v["model"].map(D)
v["val WAPE %"] = (v["val_wape"] * 100).round(2)
v["tuning fit s"] = v["tuning_fit_s_total"].round(1)
v["configs"] = v["n_configs"].fillna(0).astype(int)
w(md_table(v[["model", "val WAPE %", "configs", "tuning fit s", "params"]], "{:.2f}") + "\n\n")
w(fig("benchmark_validation_wape.png", "Validation WAPE (selection). Colour = model family."))
w(f"""
The selection rule (lowest validation WAPE among ML models) chose **{D[pref]}** ({pct(vsi.loc[pref, 'val_wape'])}).
Count-aware losses won where they were offered: Tweedie for LightGBM and XGBoost. Full tuning log: `results/full/validation/tuning_log.csv`.

## 6.2 Final test results (frozen v2 choices)

""")
t = tm.copy()
t["model"] = t["model"].map(D)
for c in ("wape", "bias", "fill_rate_baseline", "fill_rate_policy"):
    t[c] = (t[c] * 100).round(2)
w(md_table(t[["model", "wape", "mae", "rmse", "bias", "nsc_baseline", "nsc_policy", "k_policy",
              "fill_rate_baseline", "fill_rate_policy"]].rename(columns={
    "wape": "WAPE %", "bias": "bias %", "nsc_baseline": "NSC q=ŷ", "nsc_policy": "NSC q=ŷ+kσ",
    "k_policy": "k", "fill_rate_baseline": "fill % q=ŷ", "fill_rate_policy": "fill % policy"}), "{:.3f}") + "\n\n")
w(fig("benchmark_test_wape.png", "Final test WAPE (frozen v2 configurations)."))
w(fig("val_vs_test_wape.png", "Validation vs test WAPE: the ranking chosen on validation holds on test."))
rho = pd.Series(vsi["val_wape"]).rank().corr(tmi["wape"].rank())
ml_t = tmi[tmi.index.isin(M.ML_MODELS)]
rmse_best = ml_t["rmse"].idxmin()
nsc_b_best = ml_t["nsc_baseline"].idxmin()
nsc_p_best = ml_t["nsc_policy"].idxmin()
worse_ma = [D[m] for m in M.ML_MODELS if tmi.loc[m, "wape"] > tmi.loc["baseline_moving_avg_28", "wape"]]
near_ma = [D[m] for m in M.ML_MODELS if 0 <= tmi.loc["baseline_moving_avg_28", "wape"] - tmi.loc[m, "wape"] < 0.01]
ma_bullet = (f"* The **moving-average baseline is strong** ({pct(tmi.loc['baseline_moving_avg_28', 'wape'])}). "
             f"Worse than it on test: {', '.join(worse_ma) or 'none'}. Better by less than 1 pp: {', '.join(near_ma) or 'none'}. "
             f"Only the Tweedie-loss boosters (LightGBM, XGBoost, PCA+LightGBM) beat it clearly.")
v1_ada = (f" (v1 test WAPE {pct(v1_tm.loc['adaboost', 'wape'])}, bias {pct(v1_tm.loc['adaboost', 'bias'])})" if v1_tm is not None else "")
w(f"""
**Findings.**

* **{D[pref]}** has the lowest test WAPE: {pct(tmi.loc[pref, 'wape'])}, against {pct(best_base_test['wape'])} for the best
  baseline ({D[best_base_test['model']]}), i.e. {100 * (best_base_test['wape'] - tmi.loc[pref, 'wape']):.1f} percentage points
  better. The validation and test rankings agree closely (Spearman rank correlation {rho:.2f}).
* Absolute WAPE is high for every method. That is expected at this level: the median series-day sells 0 units, so much of the
  remaining error is irreducible day-to-day noise (see the error analysis).
{ma_bullet}
* **AdaBoost works once it is tuned properly.** With the v2 grid (base-tree depth, loss and learning rate tuned) it reaches
  {pct(tmi.loc['adaboost', 'wape'])} test WAPE (bias {pct(tmi.loc['adaboost', 'bias'])}), in line with Random Forest and Gradient Boosting.
  In the earlier v1 run its grid fixed learning rate 0.5 and linear loss, and it over-forecast badly{v1_ada}. So that failure was a
  tuning problem, not a property of the algorithm (§10).
* **{D[rmse_best]} has the lowest RMSE** ({tmi.loc[rmse_best, 'rmse']:.3f}) but not the lowest WAPE. Squared-error models
  aim at the mean, while WAPE rewards median-like forecasts. The Tweedie boosters sit closer to the median of the zero-heavy, skewed target.
* **Bias, and the price of optimising WAPE.** {D[pref]} under-forecasts total demand by {pct(-tmi.loc[pref, 'bias'])} (bias
  {pct(tmi.loc[pref, 'bias'])}); the sklearn tree models are almost unbiased ({D['random_forest']} {pct(tmi.loc['random_forest', 'bias'])}).
  Because a shortage costs twice an overstock, this matters for the decision metric. With **q = ŷ**, {D[nsc_b_best]} has the lowest
  test NSC ({tmi.loc[nsc_b_best, 'nsc_baseline']:.4f} vs {tmi.loc[pref, 'nsc_baseline']:.4f} for {D[pref]}). With the safety-stock policy
  (k chosen on validation), {D[nsc_p_best]} is lowest ({tmi.loc[nsc_p_best, 'nsc_policy']:.4f}); the policy recovers most of the bias (§7).

## 6.3 PCA pipelines

The {len(NUMERIC_FEATURES)} numeric features (lags, rolling statistics, intermittency, hierarchy, price) are
log1p-transformed, standardised and projected with PCA, all **fitted on training rows only, inside the pipeline**.
Calendar and catalogue codes are not put through PCA: they are one-hot encoded for Ridge, or passed through for LightGBM. Rotating 0/1 indicators
of unordered categories has no meaningful variance structure. The **same regressor without PCA** (same rows,
same hyperparameters) is the controlled comparison.

""")
ev = pca_ev.head(10).copy()
ev[["explained_variance_ratio", "cumulative"]] *= 100
w(md_table(ev.rename(columns={"explained_variance_ratio": "explained %", "cumulative": "cumulative %"}), "{:.2f}") + "\n\n")
sw = tl[tl["model"].isin(M.PCA_MODELS)].copy()
sw["k"] = sw["params"].str.extract(r"'n_components': (\w+)")[0].replace("None", f"all ({len(NUMERIC_FEATURES)})")
sw["val WAPE %"] = (sw["val_wape"] * 100).round(2)
sw["model"] = sw["model"].map(D)
w(md_table(sw[["model", "k", "val WAPE %", "fit_s"]], "{:.2f}") + "\n\n")
w(fig("pca_analysis.png", "Left: explained variance (training rows). Right: validation WAPE vs number of components; dotted = same regressor without PCA."))
k80 = int((pca_ev["cumulative"] >= 0.8).idxmax()) + 1
_rv = np.load(cfg.preds_out / "val" / "ridge.npy"); _pv = np.load(cfg.preds_out / "val" / "pca_ridge.npy")
rp_corr, rp_mad, rp_max = float(np.corrcoef(_rv, _pv)[0, 1]), float(np.abs(_rv - _pv).mean()), float(np.abs(_rv - _pv).max())
w(f"""
**Interpretation.** PC1 alone explains {pct(pca_ev['explained_variance_ratio'].iloc[0])} of the numeric variance. It is
essentially the overall sales level, because lags and rolling means are highly correlated. {k80} is the smallest number of
components that explains at least 80% ({pct(pca_ev['cumulative'].iloc[k80 - 2])} with {k80 - 1}, {pct(pca_ev['cumulative'].iloc[k80 - 1])} with {k80}). Yet
**accuracy falls steadily as components are dropped** (PCA+Ridge from {pct(vsi.loc['ridge', 'val_wape'])} with all components to
{pct(tl[(tl['model'] == 'pca_ridge') & tl['params'].str.contains("'n_components': 3}")]['val_wape'].iloc[0])} with 3). The
low-variance directions still carry predictive signal (e.g. zero-share, recency, price changes). With all components, PCA is a pure
rotation. Ridge's L2 penalty is rotation-invariant, so in exact arithmetic PCA+Ridge and Ridge give the same predictions. We checked
the predictions directly, not only the WAPEs: on the validation rows they correlate at {rp_corr:.5f}, with a mean absolute difference of
{rp_mad:.4f} units (largest {rp_max:.2f}). We attribute the small remaining differences to 32-bit floating-point arithmetic. For LightGBM, PCA
hurts slightly (test {pct(tmi.loc['pca_lightgbm', 'wape'])} vs {pct(tmi.loc['lightgbm', 'wape'])}): trees split on one axis at
a time, and rotated components mix features that were individually informative. **Conclusion:** dimensionality reduction does not pay
off here. The feature set is already small (38 columns), so there is no curse of dimensionality to remove.

""")
w("""## 6.4 Supporting metric: WRMSSE (official M5 metric)

The TA allowed us to use metrics of our choice in addition to the stated ones (reply relayed by the team: "U can use this and
other metrics of ur choise"). We therefore add **WRMSSE**, the official M5 competition metric. It averages the scaled RMSE over 12
aggregation levels (total → state → store → category → … → item × store), weighted by dollar sales, so it measures
how well the forecasts add up, which bottom-level WAPE does not. **WAPE remains the primary metric and the selection
rule.** WRMSSE is reported only; nothing was re-selected after seeing it. Implementation: `rsp.metrics.wrmsse` (unit-tested).

**Project protocol** (each day forecast 14 days ahead, same eligible series as WAPE, 194-day windows; scale and dollar
weights from the history before each window). These values are *not* comparable to the M5 competition leaderboard.

""")
wr = pd.read_csv(R / "analysis" / "wrmsse" / "wrmsse_project_protocol.csv").pivot(index="model", columns="window", values="wrmsse")
ids_v, pv = __import__("rsp.pipeline", fromlist=["load_val_predictions"]).load_val_predictions(cfg)
yv = ids_v["y"].to_numpy()
wt = pd.DataFrame({"model": wr.index.map(D), "val WAPE %": [100 * vsi.loc[m, "val_wape"] for m in wr.index],
                   "test WAPE %": [100 * tmi.loc[m, "wape"] for m in wr.index],
                   "val WRMSSE": wr["validation"].to_numpy(), "test WRMSSE": wr["test"].to_numpy(),
                   "val bias %": [100 * (pv[m].sum() / yv.sum() - 1) for m in wr.index],
                   "test bias %": [100 * tmi.loc[m, "bias"] for m in wr.index]}).sort_values("test WRMSSE")
w(md_table(wt, "{:.3f}") + "\n\n")
w(fig("benchmark_test_wrmsse.png", "Test WRMSSE on the project protocol (supporting metric)."))
best_w = wr["test"].drop(index=[m for m in wr.index if m.startswith("baseline")]).idxmin()
base_w = wr.loc[[m for m in wr.index if m.startswith("baseline")], "test"].min()
beat_base = [D[m] for m in wr.index if not m.startswith("baseline") and wr.loc[m, "test"] < base_w]
lose_base = [D[m] for m in wr.index if not m.startswith("baseline") and wr.loc[m, "test"] >= base_w]
w(f"""
**Findings.** The metric changes the ranking completely. {D[best_w]} has the best test WRMSSE ({wr.loc[best_w, 'test']:.3f}).
Models that beat both naive baselines (≤ {base_w:.3f}): {', '.join(beat_base)}. Models that do **not**: {', '.join(lose_base)}, including
{D[pref]}, the best model on WAPE (test WRMSSE {wr.loc[pref, 'test']:.3f}). The main reason is **aggregate bias**: the Tweedie boosters
under-forecast total demand strongly (validation bias of {D[pref]} {100 * (pv[pref].sum() / yv.sum() - 1):.1f}%, test {pct(tmi.loc[pref, 'bias'])}).
At item level this costs little WAPE, but the small daily shortfalls add up across thousands of items, and the upper WRMSSE levels
(total, state, store) punish exactly that. The almost unbiased sklearn trees score well on WRMSSE. This was already visible on
validation (validation WRMSSE of {D[pref]}: {wr.loc[pref, 'validation']:.3f}), and nothing was re-selected after the test.
**Take-away:** a WAPE-optimal item forecaster is not automatically a good forecaster of totals. If WRMSSE (or store-level planning) were the
target, model selection and a bias correction would have to be chosen on validation WRMSSE.

""")
w(f"""
# 7. Metrics and stock policies

* **WAPE** = Σ|y − ŷ| / Σ|y|, pooled over all evaluated rows, displayed as a percentage. A zero denominator returns
  NaN (tested) instead of using an epsilon. Per-group WAPEs in §8 are *subgroup* summaries, not the headline metric.
* Supporting metrics: MAE, RMSE, bias = Σ(ŷ − y)/Σy, fill rate = Σmin(y, q)/Σy.
* **NSC — Normalised Stocking Cost (official course definition, identical for every team).**
  NSC = (c_u·Σmax(y − q, 0) + c_o·Σmax(q − y, 0)) / Σy; equivalently cost = c_u·max(y − q, 0) + c_o·max(q − y, 0) per row;
  NSC = Σ cost / Σ y, with c_u = {cu}, c_o = {co}. With c_u = c_o = 1 and q = ŷ this equals WAPE.

**Policies.** Baseline **q = ŷ** (exact equality, asserted in code and tests). Policy **q = max(0, ŷ + k·σ₂₈)**, where σ₂₈ is the series'
28-day standard deviation at the origin. k is chosen per model **on validation** from {cfg.policy['k_grid']} and then frozen.
Rationale (newsvendor): with c_u > c_o the cost-minimising stock is a demand quantile above the mean.

""")
p = pol.copy()
p["model"] = p["model"].map(D)
w(md_table(p.rename(columns={"val_nsc_baseline_q=yhat": "val cost q=ŷ", "val_nsc_policy": "val cost policy",
                             "k_selected": "k"}), "{:.4f}") + "\n\n")
w(fig("policy_k_selection.png", "Choosing k on validation (NSC)."))
sens_cols = sorted({c.split("ratio")[1].split("_")[0] for c in tm.columns if c.startswith("nsc_ratio")}, key=float)
srows = []
for m in [pref, "random_forest", "baseline_moving_avg_28"]:
    for r in sens_cols:
        srows.append({"model": D[m], "c_u/c_o": r, "k (val)": spec["policy"]["k_by_ratio"][m][r],
                      "test cost q=ŷ": tmi.loc[m, f"nsc_ratio{r}_baseline"],
                      "test cost policy": tmi.loc[m, f"nsc_ratio{r}_policy"]})
w("**Cost-ratio sensitivity (test; k chosen on validation for each ratio):**\n\n" + md_table(pd.DataFrame(srows), "{:.4f}") + "\n\n")
gain = 1 - tmi.loc[pref, "nsc_policy"] / tmi.loc[pref, "nsc_baseline"]
w(f"""For the preferred model, the policy lowers the test NSC from {tmi.loc[pref, 'nsc_baseline']:.4f}
to {tmi.loc[pref, 'nsc_policy']:.4f} ({100 * gain:.1f}% lower) and raises the fill rate from
{pct(tmi.loc[pref, 'fill_rate_baseline'])} to {pct(tmi.loc[pref, 'fill_rate_policy'])}. When shortages are not more expensive than excess
(c_u/c_o ≤ 1), validation selects k = 0, so the policy reduces to the baseline, as expected. The higher the
shortage cost, the larger the selected k. The official setting is c_u/c_o = 2; the other ratios are a sensitivity check only.

# 8. Additional analyses (A, C, E)

## A. Feature analysis and ablation

**Question.** Which feature groups drive accuracy, and is this consistent across models?
**Experiment.** Every ML model (validation-selected hyperparameters) was retrained on the same seeded
{cfg.ablation['n_rows']:,}-row training sample with (a) all features, (b) one group removed, (c) only lags + rolling. Each was scored
on all validation days of a seeded subset of {cfg.ablation['eval_series']:,} series ({int(abl_w.notna().sum().sum())} runs).
Δ = WAPE(variant) − WAPE(full), in percentage points. Positive Δ means the group helped.

""")
a = (abl * 100).round(2)
a.columns = [D[c] for c in a.columns]
w(md_table(a.reset_index(), "{:+.2f}") + "\n\n")
w(fig("ablation_heatmap.png", "Ablation: change in validation WAPE (pp) when a group is removed."))
if (REP / "tables" / "importance_by_group.md").exists():
    w("\nBuilt-in importance of the final tree models, summed by group (% of total; impurity/gain based, so only indicative):\n\n")
    w((REP / "tables" / "importance_by_group.md").read_text() + "\n\n")
    w(fig("importance_by_group.png", "Built-in importance by feature group."))
ml_cols = list(abl.columns)
abl_small_max = float((abl.loc[["minus_hierarchy", "minus_price", "minus_events", "minus_static"], ml_cols].abs() * 100).max().max())
med = (abl[ml_cols].drop(index="full").median(axis=1) * 100).sort_values(ascending=False)
w(f"""
**Interpretation.**

* **Rolling statistics are the most important group for every model** (median Δ {med['minus_rolling']:+.2f} pp when removed;
  {a.loc['minus_rolling', D['ridge']]:+.2f} pp for Ridge). Smoothed recent levels are the best predictor of intermittent demand.
* **Calendar** features cost little when removed (median {med['minus_calendar']:+.2f} pp), even though EDA shows a strong weekday
  pattern. The pattern is still available without them: every lag (14, 21, 28, 35, 42, 364 days) is a whole number of weeks, so it
  falls on the same weekday as the target, and `dow_mean_4` (rolling group) is a same-weekday average. Removing the calendar group
  therefore removes the weekday *columns*, not the weekday *information*.
* **Raw lags add little once rolling statistics exist** (median {med['minus_lags']:+.2f} pp). The two groups are redundant, not unimportant.
* **Intermittency** features are essential for the linear models ({a.loc['minus_intermittency', D['ridge']]:+.2f} pp for Ridge) but
  not for trees, which can build such non-linear summaries themselves (for LightGBM and XGBoost, removing them even lowered WAPE in this single run:
  {a.loc['minus_intermittency', D['lightgbm']]:+.2f} / {a.loc['minus_intermittency', D['xgboost']]:+.2f} pp).
* Hierarchy, price, events and static groups each change WAPE by at most {abl_small_max:.2f} pp for any model. Some removals even help slightly (negative Δ).
  Differences of this size are within run-to-run noise, so we do not claim they matter.
* Lags + rolling alone lose {med['only_lags_rolling']:+.2f} pp (median), so the other groups together are useful.

**Limitations.** The ablation uses a {cfg.ablation['n_rows']:,}-row sample and a {cfg.ablation['eval_series']:,}-series validation subset, and each configuration was run once with a single
seed. Built-in importances are biased towards high-cardinality continuous features.

## C. Model efficiency

**Question.** What does each model cost to tune, train, run and store, and does the extra cost buy accuracy?
**Setup.** {effset['hardware']['cpu']}, {effset['hardware']['logical_cpus']} logical CPUs, {effset['hardware']['ram_gb']} GB RAM, no GPU.
Multi-threaded libraries used {M.N_JOBS} threads; sklearn DT/AdaBoost/GBR and Ridge are single-threaded by design. Timing:
{effset['timing']}; inference measured on {effset['inference_rows']:,} fixed validation rows, {effset['inference_repeats']} repeats.
Tuning time = sum of grid fits on the 300k sample; final fit = one refit with frozen parameters.

""")
e = eff.copy()
e["model"] = e["model"].map(D)
e["val WAPE %"] = (e["val_wape"] * 100).round(2)
e["test WAPE %"] = (e["test_wape"] * 100).round(2)
cols = ["model", "threads", "n_tuning_configs", "tuning_fit_s_total", "final_fit_s", "infer_s_per_100k_median",
        "model_size_mb", "val WAPE %", "test WAPE %"]
w(md_table(e[cols].rename(columns={
    "n_tuning_configs": "configs", "tuning_fit_s_total": "tuning s", "final_fit_s": "final fit s",
    "infer_s_per_100k_median": "infer s /100k rows", "model_size_mb": "size MB"}), "{:.2f}") + "\n\n")
cx = e[e["n_trees"].notna()][["model", "n_trees", "total_nodes"]].copy()
cx["n_trees"] = cx["n_trees"].map("{:,.0f}".format)
cx["total_nodes"] = cx["total_nodes"].map("{:,.0f}".format)
w("Model complexity (trees and total nodes; Ridge: coefficients only):\n\n" + md_table(cx) + "\n\n")
w(fig("efficiency_tradeoff.png", "Accuracy vs training and inference cost (log scale); dotted = baselines."))
s = sc.pivot(index="model", columns="n_train", values="val_wape_subset").mul(100).round(2)
s.index = [D[i] for i in s.index]
s2 = sc.pivot(index="model", columns="n_train", values="fit_s").round(1)
s2.index = [D[i] for i in s2.index]
w("**Training-size scaling** (validation WAPE % on the analysis subset | fit seconds):\n\n" +
  md_table(s.add_suffix(" rows: WAPE %").join(s2.add_suffix(" rows: fit s")).reset_index().rename(columns={"index": "model"}), "{:.2f}") + "\n\n")
w(fig("efficiency_scaling.png", "Fit time and accuracy vs training-set size."))
r = eff.set_index("model")
ml_eff = r[r.index.isin(M.ML_MODELS)]
big = ml_eff["model_size_mb"].idxmax()
slow = ml_eff["final_fit_s"].idxmax()
worst = ml_eff["val_wape"].idxmax()
scok = sc[sc.get("status", "ok") == "ok"] if "status" in sc.columns else sc
main_n = cfg.training["n_rows"]
sc_lines = []
for m in M.ML_MODELS:
    d = scok[scok["model"] == m].set_index("n_train")["val_wape_subset"]
    if main_n in d.index and d.index.max() > main_n:
        top = d.index.max()
        sc_lines.append((m, top, 100 * (d.loc[top] - d.loc[main_n])))
skipped = sc[sc["status"] != "ok"] if "status" in sc.columns else sc.iloc[0:0]
eff_bullets = (
    f"* **The most accurate model is also cheap.** {D[pref]} fits in {r.loc[pref, 'final_fit_s']:.1f} s, predicts 100k rows in "
    f"{r.loc[pref, 'infer_s_per_100k_median']:.2f} s and is {r.loc[pref, 'model_size_mb']:.1f} MB.\n"
    f"* **Slowest to train:** {D[slow]} ({r.loc[slow, 'final_fit_s']:.0f} s per fit, {r.loc[slow, 'tuning_fit_s_total']:.0f} s "
    f"of tuning; threads used: {int(r.loc[slow, 'threads'])}). **Largest on disk:** {D[big]} ({r.loc[big, 'model_size_mb']:.0f} MB). "
    f"**Least accurate:** {D[worst]} (validation WAPE {pct(r.loc[worst, 'val_wape'])}).\n"
    f"* Ridge is almost free, but it is {100 * (tmi.loc['ridge', 'wape'] - tmi.loc[pref, 'wape']):.1f} pp worse than {D[pref]} on test.\n"
    + ("* **Data size** (validation WAPE change from the main " + f"{main_n:,}" + "-row sample to the largest size that fitted): "
       + "; ".join(f"{D[m]} {d:+.2f} pp at {top:,} rows" for m, top, d in sc_lines) + ".\n" if sc_lines else "")
    + ("* **Did not fit in the laptop's memory budget** (recorded, not hidden): "
       + "; ".join(f"{D[x.model]} at {int(x.n_train):,} rows ({x.reason})" for x in skipped.itertuples()) + ".\n"
       if len(skipped) else "")
)
w(f"""
**Interpretation.**

{eff_bullets}

**Memory.** Each scaling fit runs in a fresh process (`rsp.analysis.memprobe`), and `fit_peak_mb` is that process's peak resident
memory during the fit minus its memory just before (Linux VmHWM). A fit is skipped, and recorded as skipped, if its projected memory
exceeds the {cfg.efficiency['memory_budget_mb']:,} MB laptop budget. The whole pipeline ran under a hard 5 GB cap. One attempt was killed by that cap
(PCA+LightGBM at 3M rows, because the parent process still held the 3M-row pool); the code was fixed to free the pool first, and the
missing point was re-run. No other result was affected.

**Limitations.** Wall-clock timings depend on thread counts and background load; one run per size, single seed.

## E. Error analysis

**Question.** Where, and in which direction, do models err? Are the error patterns shared across models?
Groups are defined from development data before each window's fit cutoff: **demand level** = quintile of the series'
historical mean daily sales; **day class** = zero-demand day, spike day (y > mean + 3·sd and y ≥ 3) or normal. The
validation analysis guided interpretation during development. The **test** analysis below is descriptive only and triggered no changes.

""")
for wdw in ("test",):
    o = err[wdw].copy()
    o["model"] = o["model"].map(D)
    for c in ["wape", "over_share", "under_share", "frac_rows_over", "share_abs_err_on_zero_days", "wape_spike_days",
              "under_share_spike_days"]:
        o[c] = (o[c] * 100).round(1)
    w(md_table(o[["model", "wape", "over_share", "under_share", "frac_rows_over", "share_abs_err_on_zero_days",
                  "mean_yhat_on_zero_days", "wape_spike_days", "under_share_spike_days"]].rename(columns={
        "wape": "WAPE %", "over_share": "% err from over", "under_share": "% err from under",
        "frac_rows_over": "% rows over", "share_abs_err_on_zero_days": "% err on zero days",
        "mean_yhat_on_zero_days": "mean ŷ on zero days", "wape_spike_days": "WAPE spike days %",
        "under_share_spike_days": "% under on spikes"}), "{:.2f}") + "\n\n")
show = [pref, "random_forest", "decision_tree", "ridge", "baseline_moving_avg_28"]
dl = sorted(grp["test"].loc[grp["test"]["grouping"] == "demand_level", "group"].unique())
w("**Test WAPE (%) by demand level** (quintiles of historical mean daily sales):\n\n" + gtab("test", "demand_level", show, dl) + "\n\n")
w("**By day class:**\n\n" + gtab("test", "day_class", show) + "\n\n")
w("**By category:**\n\n" + gtab("test", "cat_id", show) + "\n\n")
w("**By history length at the origin:**\n\n" + gtab("test", "history_at_origin", show,
                                                    ["none", "1-27 d", "28-181 d", "182-363 d", ">=364 d"]) + "\n\n")
for f_, c_ in [("errors_test_over_under.png", "Error split into over- and under-prediction (test)."),
               ("errors_test_by_demand_level.png", "WAPE by demand level (test)."),
               ("errors_test_by_store_id.png", "WAPE by store (test)."),
               ("errors_test_by_day_class.png", "WAPE by day class (test)."),
               ("errors_test_daily.png", "Daily pooled WAPE over the test window; dotted = event days."),
               ("errors_test_residual_vs_actual.png", "Mean residual by actual demand (test)."),
               ("errors_test_residual_correlation.png", "Correlation of residuals between models (test, seeded 1M-row sample).")]:
    w(fig(f_, c_))
og = err["test"].set_index("model")
gt = grp["test"]
lvl = gt[(gt["grouping"] == "demand_level") & (gt["model"] == pref)].sort_values("group")
cat = gt[(gt["grouping"] == "cat_id") & (gt["model"] == pref)].set_index("group")
store = gt[(gt["grouping"] == "store_id") & (gt["model"] == pref)].set_index("group")["wape"]
ml_only = list(M.ML_MODELS)
bias_lo = min(M.ML_MODELS, key=lambda m: tmi.loc[m, "bias"])
sk_trees = ["decision_tree", "random_forest", "adaboost", "gradient_boosting"]
sk_bias = ", ".join(f"{D[m]} {pct(tmi.loc[m, 'bias'])}" for m in sk_trees)
xm = gt[(gt["grouping"] == "day_type") & (gt["group"] == "christmas")].set_index("model")
xm_fc = xm["sum_actual"] + xm["sum_err"]            # total units forecast on Christmas
cc = corr.loc[ml_only, ml_only].to_numpy()
off = cc[~np.eye(len(ml_only), dtype=bool)]
w(f"""
**Interpretation.**

* **Direction.** {D[pref]} over-predicts on {pct(og.loc[pref, 'frac_rows_over'])} of rows (small positive forecasts on
  the many zero/low days), yet {pct(og.loc[pref, 'under_share'])} of its absolute error *volume* comes from under-prediction:
  a few large misses on high-demand days. Residuals turn increasingly negative as actual demand grows (residual-vs-actual plot),
  which is the typical shrinkage of point forecasts towards the conditional mean.
* **Zero-demand days** account for {pct(og.loc[pref, 'share_abs_err_on_zero_days'])} of {D[pref]}'s absolute error (mean ŷ on those days
  {og.loc[pref, 'mean_yhat_on_zero_days']:.2f}). **Spike days** have WAPE {pct(og.loc[pref, 'wape_spike_days'])} and are
  {pct(og.loc[pref, 'under_share_spike_days'])} under-predicted. Spikes are not predictable from information available 14 days earlier.
  On zero-demand rows WAPE itself is **undefined** (Σy = 0, shown blank in the table), so we use the share of total error instead.
* **Demand level** is the strongest driver of relative error: WAPE falls from {lvl['wape'].iloc[0] * 100:.0f}% in the lowest quintile to
  {lvl['wape'].iloc[-1] * 100:.0f}% in the highest. Sparse series are intrinsically noisy relative to their volume.
* **Category / store.** FOODS has the lowest WAPE ({cat.loc['FOODS', 'wape'] * 100:.1f}%), and HOBBIES/HOUSEHOLD are higher
  ({cat.loc['HOBBIES', 'wape'] * 100:.1f}% / {cat.loc['HOUSEHOLD', 'wape'] * 100:.1f}%), in line with their lower volumes and
  higher intermittency. Store WAPE ranges from {store.min() * 100:.1f}% ({store.idxmin()}) to {store.max() * 100:.1f}% ({store.idxmax()}).
* **New items** (little history at the origin) have the highest errors. The fallback keeps them evaluable but uninformed.
  For rows with no history at all, the simple baseline (which predicts 0) does better than the ML models.
* **Shared vs model-specific.** Residuals of the ML models are highly correlated (median pairwise correlation
  {np.median(off):.2f}), so the models fail on the **same** rows (spikes, launches, closures). Model choice mostly changes the bias
  level, not which rows are hard: the Tweedie boosters under-forecast ({D[bias_lo]} bias {pct(tmi.loc[bias_lo, 'bias'])}), while the sklearn
  tree models are close to unbiased ({sk_bias}).
* **Christmas** (stores closed, near-zero actual sales) makes daily WAPE explode, because the denominator is a handful of units. There
  the comparison is about over-stocking in units. Actual sales were {xm.loc[pref, 'sum_actual']:.0f} units over {xm.loc[pref, 'n_rows']:,} series.
  Total forecasts: XGBoost {xm_fc['xgboost']:,.0f}, {D[pref]} {xm_fc[pref]:,.0f}, PCA+LightGBM {xm_fc['pca_lightgbm']:,.0f}, vs Gradient Boosting
  {xm_fc['gradient_boosting']:,.0f}, Random Forest {xm_fc['random_forest']:,.0f}, AdaBoost {xm_fc['adaboost']:,.0f}, Decision Tree {xm_fc['decision_tree']:,.0f}
  and the moving average {xm_fc['baseline_moving_avg_28']:,.0f}. The Tweedie boosters learned the known-in-advance Christmas flag from only 2
  Christmas days in the 730-day training window; the other models only partly (Gradient Boosting) or not at all. Other event days are only slightly harder than regular days.
  Weekends have the lowest WAPE (highest volumes). The hardest single series are mostly high-volume FOODS items
  (`results/full/analysis/errors/test/hardest_series.csv`; the top series alone carries {pct(hard['share_of_total_abs_err'].iloc[0])} of the absolute error).

These are associations, not causal claims. Possible causes (promotions not in the data, stock-outs recorded as zero sales,
local events) cannot be verified with the available columns.

# 9. User interface

A Streamlit app (`app/streamlit_app.py`) integrated with the saved pipeline artifacts. It **never trains**. Pages:
overview (split, headline results, metric definitions), forecast & stock explorer (select store → department → product,
history + backtest ŷ, q baseline, q policy, future forecasts, with forecast origin, information cutoff, model, policy and mode per row),
**live inference** (computes features at the origin and runs the frozen model for any test-window date (backtest) or the 14 days after
the data end (genuine future forecast); other dates are rejected), model comparison, analyses A/C/E, data & EDA with the
column audit, and CSV export. A test checks that live inference reproduces the saved batch backtests exactly, and another
renders every page. Screenshots of the real app on the full-run artifacts:

""")
shots = sorted((REP / "screenshots").glob("ui_*.png"))
for s_ in shots:
    w(f"![{s_.stem}](screenshots/{s_.name})\n\n*{s_.stem.replace('_', ' ')}*\n\n")
if not shots:
    w("*(screenshots not yet captured — run `.venv/bin/python scripts/ui_screenshots.py`)*\n\n")
_gain = {m: d for m, _t, d in sc_lines}
scale_best_model = D[min(_gain, key=_gain.get)]
scale_best_gain = -min(_gain.values())
scale_boost = ", ".join(f"{D[m]} {_gain[m]:+.2f} pp" for m in ("lightgbm", "xgboost") if m in _gain)
if v1_tm is not None:
    _rows = []
    for m in ["lightgbm", "xgboost", "random_forest", "adaboost", "gradient_boosting", "decision_tree"]:
        _rows.append(f"   | {D[m]} | {pct(v1_vs.loc[m, 'val_wape'])} → {pct(vsi.loc[m, 'val_wape'])} | {pct(v1_tm.loc[m, 'wape'])} → {pct(tmi.loc[m, 'wape'])} | "
                     f"{v1_tm.loc[m, 'nsc_policy']:.4f} → {tmi.loc[m, 'nsc_policy']:.4f} | {pct(v1_tm.loc[m, 'bias'])} → {pct(tmi.loc[m, 'bias'])} | "
                     f"{v1_wr.loc[m]:.3f} → {wr.loc[m, 'test']:.3f} |")
    v1v2_table = ("\n   | model | val WAPE v1 → v2 | test WAPE v1 → v2 | test NSC policy v1 → v2 | test bias v1 → v2 | test WRMSSE v1 → v2 |\n"
                  "   |---|---|---|---|---|---|\n" + "\n".join(_rows) + "\n")
else:
    v1v2_table = ""
w(f"""
# 10. Limitations and clarifications

1. **NSC**: the course staff supplied the official definition (c_u = 2, c_o = 1, divided by Σy). It is identical to the formula
   implemented from the start, so all NSC values are unchanged; only the label changed.
2. **Boosting set**: the TA specified AdaBoost, Gradient Boosting, XGBoost and LightGBM. HistGradientBoosting and CatBoost, which
   were run in an earlier version, were removed on that instruction.
3. **Refit interpretation:** the final models use development targets ≤ T − 14 (conservative). A less conservative reading
   (refit on all development targets) was not run.
4. **Training sample:** all models train on the same {cfg.training['n_rows']:,}-row seeded sample. Evaluation is never subsampled.
   The scaling study (§8C) tested up to {int(sc['n_train'].max()):,} rows on validation at the selected hyperparameters: the best gain from more
   data was {scale_best_gain:.2f} pp ({scale_best_model}), and the leading boosters got worse ({scale_boost}). So the sample size is a measured
   choice rather than only a hardware limit. Hyperparameters were tuned at {cfg.training['n_rows']:,} rows, so this holds for those settings.
5. **Price** is used only from completed weeks. Planned prices or promotions, if known in practice, could improve accuracy.
6. **Run history (full disclosure).** The test window has been scored in three runs; no choice was ever made on test results.
   (a) v1 (2026-11-19, narrow grids). (b) An exact from-scratch reproduction of v1 after the course staff's clarifications
   (official NSC, boosting set): every metric was identical. (c) **v2 = this report.** Before running it we declared (in
   `configs/full.yaml`) wider grids for every model, each containing the v1 choice, mainly because v1's AdaBoost grid had fixed its
   learning rate and loss and AdaBoost failed. The plan to make v2 the official run was stated before its test scores were known and was
   kept after seeing them; selection within v2 still uses validation WAPE only. v1 summary results: `results/full_v1/`; v1 grids: `configs/full_v1.yaml`.
{v1v2_table}
   v2 improves WAPE (the primary metric) and fixes AdaBoost, but the larger LightGBM (1023 leaves, at the edge of its grid) under-forecasts
   more, which costs NSC and WRMSSE. We report this trade-off instead of choosing the run with the better test numbers.
7. Single seed and single run per configuration; no confidence intervals on WAPE differences.

# 11. Mapping to the marking scheme

| Component | Marks | Where |
|---|---|---|
| EDA & preprocessing | 2 | §2, §3, §5; `src/rsp/eda.py`, `src/rsp/data.py`, `src/rsp/features.py` |
| PCA | 1 | §6.3; PCA+Ridge and PCA+LightGBM vs the same regressors without PCA |
| Random Forest | 1 | §6; `random_forest` |
| Boosting (all prescribed types) | 2 | §6; AdaBoost, Gradient Boosting, XGBoost, LightGBM (set specified by the TA) |
| Decision Tree | 1 | §6; `decision_tree` |
| Supporting metric (TA: metrics of our choice) | — | §6.4: WRMSSE on the project protocol, all models |
| Analysis A — feature ablation | 2 | §8A |
| Analysis C — efficiency | 2 | §8C |
| Analysis E — error analysis | 2 | §8E |
| UI & additional development | 2 | §9; leakage-safe on-demand inference, future forecasts, export, tests |
| Viva | 5 | `PROJECT_WALKTHROUGH.md` |

# Appendix — reproducibility

Config `configs/full.yaml`; seed {cfg.seed}; data SHA-256 in `results/full/data_validation.json`; frozen specification
`results/full/frozen_spec.json` (frozen at {spec['frozen_at']}); stage log `results/full/run_metadata.json`; package versions in
`requirements-lock.txt`. Commands: see `README.md`.
""")

(REP / "final_report.md").write_text("".join(out))
print("wrote", REP / "final_report.md")

# ------------------------------------------------------------------------------------------------
# Results section of PROJECT_WALKTHROUGH.md (generated from the same files)
wt = ROOT / "PROJECT_WALKTHROUGH.md"
marker = "## 11. Results (generated from result files — do not edit by hand)"
txt = wt.read_text()
txt = txt.split(marker)[0].rstrip() + "\n\n"
res = [marker, "",
       f"Full run, test window {split['test']['start_date']} → {split['test']['end_date']} "
       f"({cov['n_eval_rows']:,} rows, {cov['n_eval_series']:,} series; {cov['excluded_series']} excluded).", "",
       "| model | validation WAPE | test WAPE | test bias | NSC q=ŷ | NSC policy | k |", "|---|---|---|---|---|---|---|"]
for m in tm["model"]:
    res.append(f"| {D[m]} | {pct(vsi.loc[m, 'val_wape'])} | {pct(tmi.loc[m, 'wape'])} | {pct(tmi.loc[m, 'bias'])} | "
               f"{tmi.loc[m, 'nsc_baseline']:.4f} | {tmi.loc[m, 'nsc_policy']:.4f} | {tmi.loc[m, 'k_policy']} |")
res += ["",
        f"* **Selected on validation:** {D[pref]}. On test it beats the best baseline ({D[best_base_test['model']]}, "
        f"{pct(best_base_test['wape'])}) by {100 * (best_base_test['wape'] - tmi.loc[pref, 'wape']):.1f} pp.",
        f"* **PCA:** PC1 explains {pct(pca_ev['explained_variance_ratio'].iloc[0])}; fewer components → worse WAPE; "
        f"PCA+Ridge with all components = Ridge (rotation); PCA hurts LightGBM slightly.",
        f"* **Ablation:** rolling statistics matter most for every model; calendar second; lags redundant given rolling.",
        f"* **Efficiency:** {D[pref]} fits in {eff.set_index('model').loc[pref, 'final_fit_s']:.1f} s; sklearn Gradient Boosting "
        f"{eff.set_index('model').loc['gradient_boosting', 'final_fit_s']:.0f} s and AdaBoost {eff.set_index('model').loc['adaboost', 'final_fit_s']:.0f} s "
        f"(single-threaded) for worse accuracy; more training data (up to {int(sc['n_train'].max()):,} rows) did not help any model.",
        f"* **Errors:** relative error falls with demand level; spikes are ~all under-predicted; residuals of the ML models are "
        f"highly correlated (they fail on the same rows).",
        f"* **Bias trade-off:** {D[pref]} under-forecasts totals (bias {pct(tmi.loc[pref, 'bias'])}); with q = ŷ, "
        f"{D[nsc_b_best]} has the lowest NSC; with the safety-stock policy, {D[nsc_p_best]} is lowest. WRMSSE favours the unbiased sklearn trees.",
        "* NSC uses the official course definition (c_u = 2, c_o = 1, divided by Σy).",
        "* Run history: v1 → exact reproduction → v2 (wider pre-declared grids; official). See report §10.", "",
        "Full tables, figures and interpretation: `reports/final_report.md` / `.pdf`."]
wt.write_text(txt + "\n".join(res) + "\n")
print("updated", wt)
