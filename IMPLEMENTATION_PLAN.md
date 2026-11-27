# Implementation Plan — Retail Stock Planning ("How Many Should We Stock?")

This plan was written **before** implementation, from the two supplied PDFs (the
authoritative sources) and an inspection of the actual data in `Dataset/`.
Items marked **[official]** come from the PDFs; items marked **[our choice]** are
implementation decisions we made and must be able to defend.

---

## 0. What we are building, in one paragraph

For every *series* (one product in one store) and every day *t* of the test
window, we output two numbers: **ŷ** (how many units we think will sell on day
*t*) and **q** (how many units we decide to stock for day *t*). Both must be
computed using **only information available at the end of day t − 14**
[official]. Forecast accuracy is measured with **WAPE** [official]; stocking
decisions with a stocking-cost metric (official "NSC" formula not supplied, see §6).

## 1. The data we actually have

The PDFs recommend the Hugging Face `autogluon/fev_datasets` `m5_1D` config. The
folder we were given contains the **original M5 CSV files** (Kaggle layout), from
which `m5_1D` is derived. We use these local files and build the daily
product-store-date table ourselves [our choice; documented as a deviation of
*format*, not of content].

| File | Content | Shape |
|---|---|---|
| `sales_train_evaluation.csv` | 30,490 series × 1,941 daily unit-sales columns `d_1..d_1941` | wide |
| `calendar.csv` | 1,969 dates (28 beyond the sales data): weekday, events, SNAP flags, week id | |
| `sell_prices.csv` | weekly price per (store, item, week) — 6.84 M rows | long |
| `sales_train_validation.csv`, `sample_submission.csv` | Kaggle artefacts: subset of the evaluation file / submission template | **not used** |

**What one series is:** the daily unit sales of one `item_id` in one `store_id`
(e.g. `FOODS_3_090_CA_3`). It also has static attributes `dept_id`, `cat_id`,
`state_id`.

**Missing vs zero.** Profiling showed: every unit ever sold occurs in a week that
has a price record, and once an item gets its first price record it never has a
gap. So the days *before* an item's first price week are "item not yet listed in
this store" — **missing**, not zero demand (12.3 M cells). Zeros on listed days are
genuine zero sales (59.6 % of valid observations). We never fill missing targets
with zero.

## 2. Pipeline diagram

```mermaid
flowchart TD
  A[1. Inspect & validate schema<br/>in: raw CSVs  out: validation report] --> B
  B[2. Global calendar + chronological split<br/>D=1941, n_test=round 0.1·D =194<br/>out: split.json] --> C
  C[3. EDA on development data only<br/>out: figures + tables] --> D
  D[4. Column availability audit<br/>static / known-in-advance / outcome-like] --> E
  E[5. Leakage-safe features at origin t-14<br/>out: feature matrices] --> F
  F[6. Chronological validation & tuning<br/>fit on targets ≤ V-14, score on validation window] --> G
  G[7. Model benchmarking<br/>DT, RF, 4 boosting, PCA pipelines, baselines] --> H
  H[8. Stock-policy selection on validation<br/>q = ŷ baseline vs safety-stock policy] --> I
  I[9. Three analyses on validation<br/>A ablation · C efficiency · E error] --> J
  J[10. FREEZE spec → refit on dev targets ≤ T-14<br/>single final test evaluation] --> K
  K[11. Saved artefacts: models, predictions, metrics, report] --> L
  L[12. Streamlit UI reading saved artefacts]
```

A rendered PNG version is saved at `reports/figures/pipeline_diagram.png`.

| Stage | Input | Output |
|---|---|---|
| 1 Inspect/validate | raw CSVs | `artifacts/data/*.npy`, `meta.parquet`, `calendar.parquet`, `reports/tables/data_validation.json` |
| 2 Split | D, calendar | `artifacts/data/split.json` (exact dates, n_test, excluded series) |
| 3 EDA | development slice only | `reports/figures/eda_*.png`, `reports/tables/eda_*.csv` |
| 4 Audit | schema | `reports/tables/column_audit.csv` |
| 5 Features | arrays + forecast origin | feature DataFrame (built on the fly, deterministic) |
| 6–7 Tune/benchmark | train rows (targets ≤ V−14), validation window | `results/validation/*` |
| 8 Policy | validation predictions | chosen safety factor `k` |
| 9 Analyses | validation (A, C, E) + test (E, descriptive only) | `results/analysis_*` |
| 10 Freeze & final | `frozen_spec.json` | `results/final/*`, `artifacts/predictions/*` |
| 12 UI | saved artefacts only | interactive app — never retrains |

## 3. Temporal protocol [official rules + our concrete choices]

- D = 1,941 calendar days (2011-01-29 → 2016-05-22, calendar verified contiguous).
- **n_test = round(0.10 × 1941) = round(194.1) = 194** (ordinary rounding; no .5 tie arises).
- **Test window:** 2015-11-11 (`d_1748`) → 2016-05-22 (`d_1941`) [official rule].
- **Development:** 2011-01-29 → 2015-11-10.
- **Validation window [our choice]:** last 194 days of development, 2015-05-01 (`d_1554`) → 2015-11-10 (`d_1747`) — same length as the test window so validation mimics the test.
- **Training targets for validation models:** dates ≤ 2015-04-17 (= V − 14, the first validation forecast origin).
- **Final refit [our conservative reading]:** the statement allows "refit on all development data", but also forbids information after t − 14. We reconcile these by refitting on development targets ≤ 2015-10-28 (= T − 14, first test origin). The 13 development days between 2015-10-29 and 2015-11-10 are still used as *lag inputs*, never as training targets.
- **Fixed-model rolling-origin simulation:** one model per window, fitted once. For each later target day t, its lag features are refreshed from actual observations up to t − 14 (this includes test-window actuals once they are ≥ 14 days old — that is information a retailer genuinely has). Hyperparameters, features, preprocessing and the stock policy stay frozen. Test outcomes are never used to select anything.

### Forecast origin, target date, and what is known

```
         ... history ... | origin o = t-14 |  13 unknown days  | target t
 sales y:   known        |  known (last)   |  NOT usable       |  predict ŷ_t, choose q_t
 calendar/events/SNAP for t: known in advance (published schedules)
 price: we use the price known at o (conservative; see audit)
```

**One supervised training example** = one (series, target day t) pair: the
feature vector computed at origin t − 14, and the label y_t (units sold on t).

### Worked example (series FOODS_3_090_CA_3, target t = 2016-01-20)

Origin o = 2016-01-06. Allowed sales values are y up to 2016-01-06.

| feature | definition | days used |
|---|---|---|
| `lag_14` | y[2016-01-06] | same weekday as t, two weeks back |
| `lag_21` | y[2015-12-30] | |
| `lag_28` | y[2015-12-23] | |
| `rmean_7` | mean y over 2015-12-31 … 2016-01-06 | window ends at origin |
| `rmean_28` | mean y over 2015-12-10 … 2016-01-06 | |
| `dow_mean_4` | mean of lag_14, lag_21, lag_28, lag_35 | same weekday as t |
| `lag_364` | y[2015-01-21] | same weekday one year earlier |
| `dow`, `month`, events, `snap` | properties of **2016-01-20** | known in advance |
| `price_origin` | sell price in the week containing 2016-01-06 | known at origin |

y[2016-01-07 … 2016-01-20] are **never** read. A unit test perturbs exactly those
values and asserts the prediction is unchanged. (`PROJECT_WALKTHROUGH.md` prints
the real numbers for this example, generated by code.)

**ŷ vs q.** ŷ is a *forecast* (a statement about the world). q is a *decision*
(what we put on the shelf). Baseline q = ŷ [official requirement, always
reported]. An improved policy q = max(0, ŷ + k·σ̂) adds safety stock, where σ̂ is
the series' 28-day standard deviation known at the origin and k is chosen on
validation.

## 4. Features [our choice, all computed from data ≤ origin]

Groups (used in the ablation study): **lags** (14, 21, 28, 35, 42, 364),
**rolling** (means 7/28/56/182, std 28, max 28, zero-fraction 28, same-weekday
mean, trend ratio, expanding mean), **intermittency/history** (days since last
sale, history length), **hierarchy** (item-across-stores and store-dept 28-day
means), **price** (price at origin, relative to 1-year mean, 4-week change),
**calendar** (dow, day of month, month, week of year, weekend), **events/SNAP**
(event-type flags for t, Christmas flag, SNAP flag for the store's state),
**static** (store, state, category, department codes).

Rolling statistics are computed from cumulative sums **indexed at the origin**,
so a "shift before rolling" is built in. Short-history fallback (deterministic,
no fitted statistics): missing lags → expanding mean at origin → 0; a
`hist_len` feature tells the model how much history exists. Usage is reported.

`item_id` is not used as a raw categorical (3,049 levels; identity is already
carried by the series' own lag/rolling features). No target encoding is used.

## 5. Models [official list + boosting set]

> **Update (after implementation):** the TA specified the boosting set as AdaBoost, Gradient Boosting, XGBoost and LightGBM;
> HistGradientBoosting and CatBoost (in the original plan below) were removed. The official NSC definition equals §6's formula.
> **Update (v2, 2026-11-27):** the "small pre-declared grids" below were widened for every model before a second full run
> (`configs/full.yaml`; v1 grids in `configs/full_v1.yaml`), mainly to tune AdaBoost's loss and learning rate. See report §10.

| Family | Implementation |
|---|---|
| Baselines | seasonal naive ŷ = y[t−14]; moving average ŷ = mean y over the 28 days ending t−14 |
| Decision Tree [official] | `sklearn.tree.DecisionTreeRegressor` |
| Random Forest [official] | `sklearn.ensemble.RandomForestRegressor` |
| Boosting [official, list unspecified at planning time] | **planned (later reduced by the TA, see note above)**: AdaBoost (`AdaBoostRegressor`), Gradient Boosting (`GradientBoostingRegressor`), Histogram GB (`HistGradientBoostingRegressor`), XGBoost, LightGBM, CatBoost |
| PCA [official] | StandardScaler → PCA (numeric features) + one-hot static/calendar → Ridge; and the same with LightGBM. Each compared with the identical regressor **without** PCA. |

All trained on the **same** sampled training rows, scored on the **same**
validation rows, with small pre-declared hyperparameter grids, fixed seeds.
Forecasts are clipped at 0 (sales cannot be negative) for every model.

## 6. Metrics

- **WAPE** = Σ|y − ŷ| / Σ|y|, pooled over all evaluated rows, shown as a
  percentage. If Σ|y| = 0 the function returns NaN and reports it (no epsilon).
- Supporting: MAE, RMSE, bias (Σ(ŷ−y)/Σy).
- **Stocking cost (planned as provisional; later confirmed as the official NSC by the course staff):**
  `cost = c_u·max(y−q,0) + c_o·max(q−y,0)`, `NSC_prov = Σcost / Σy`.
  Defaults c_u = 2 (lost sale), c_o = 1 (excess unit) — configurable; a
  sensitivity table across cost ratios is reported.

## 7. Additional analyses (user-selected: A, C, E)

- **A Feature analysis & ablation:** drop each feature group, all models, validation WAPE; PCA component sweep.
- **C Efficiency:** tuning time, final fit time, inference time (repeated, per 100k rows), on-disk model size, thread settings, WAPE-vs-cost plot, training-size scaling.
- **E Error analysis:** residuals, over/under-prediction, by store/category/department/demand-level (levels defined on development data), zero-demand vs high-demand days, by date/events, error correlation between models.

## 8. Compute plan

12-core i5-12450H, 14 GB RAM (~6 GB free), no GPU used. Full data as compact
NumPy arrays (~1.5 GB). Training uses a seeded random sample of rows (smoke: small,
full: 300k) from the 2 years before the cutoff — needed because sklearn
DT/RF/AdaBoost/GBR cannot fit 40 M rows here. **Evaluation is never subsampled:**
all eligible validation and test rows are scored.

## 9. Deliverables

`README.md`, `REQUIREMENTS_CHECKLIST.md`, `PROJECT_WALKTHROUGH.md`,
`reports/final_report.md` + `.pdf`, `reports/presentation_outline.md`, the
`src/rsp` package, `configs/`, `tests/`, `app/streamlit_app.py`.
