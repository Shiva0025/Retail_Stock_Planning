---
title: "Retail Stock Planning on M5 Daily Sales"
subtitle: "Machine Learning Project Report | Problem ID: PID 3 | Team: WhatsUp"
problem_id: "PID 3"
team_name: "WhatsUp"
team_members: "Tatwik Sai Molleti (BT2024200), Farhan Mohammed (BT2024140), Shiva Reddy Madire (BT2024218), Saketh (BT2024085), Rohith Sai Kandhagatla (IMT2024042)"
date: "2026-11-27"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
---

> **Summary.** All numbers below are computed from the saved full evaluation outputs (`results/full/`, 30,490 series).
> Primary forecast accuracy metric: **WAPE**. Inventory decision metric: **NSC** (`c_u = 2` per unit short, `c_o = 1`
> per unit left over, normalized by total demand). Supporting hierarchical metric: **WRMSSE** (§6.4).

# Team Details and Project Links

* **Problem ID:** PID 3
* **Team Name:** WhatsUp
* **Team Members:** Tatwik Sai Molleti (`BT2024200`), Farhan Mohammed (`BT2024140`), Shiva Reddy Madire (`BT2024218`), Saketh (`BT2024085`), Rohith Sai Kandhagatla (`IMT2024042`)

| Resource | Details / Link |
|---|---|
| GitHub Repository | [https://github.com/Shiva0025/Retail_Stock_Planning](https://github.com/Shiva0025/Retail_Stock_Planning) |
| Interactive Dashboard Source | [app/streamlit_app.py](https://github.com/Shiva0025/Retail_Stock_Planning/blob/main/app/streamlit_app.py) (local Streamlit app via `streamlit run app/streamlit_app.py`, no web deployment) |
| Dataset Source (Kaggle M5) | [https://www.kaggle.com/competitions/m5-forecasting-accuracy/data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) |
| Reference Benchmark Catalog | [https://huggingface.co/datasets/autogluon/fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets) |
| Pretrained Artifacts (Folder) | [Google Drive Folder](https://drive.google.com/drive/folders/1Q0lyBo_yADIjGhJqh9_NL-J21Fpuumkc?usp=sharing) |
| Pretrained Bundles (`artifact_links.json`) | [Core bundle zip](https://drive.google.com/file/d/1pQpkVGyIyxVKjWOMxyr4WjFCYQmXqv9Y/view?usp=sharing), [Features bundle zip](https://drive.google.com/file/d/1qm-wiQx4S4cpKXUBh7mS1HNE0qi6A9U8/view?usp=sharing) |

# 1. Problem formulation

For every series (one product in one store) and every day *t* in the test window, the pipeline outputs:

* **ŷ**: predicted units sold on day *t* (evaluated with **WAPE**), and
* **q**: recommended units to stock for day *t* (evaluated with **Normalized Stocking Cost**).

Every decision for day *t* is made at the **end of day t − 14** (the *forecast origin*). Predictions use historical
sales only up to *t − 14*, calendar and event indicators known in advance for day *t*, and static product metadata.
Alongside the baseline stock rule **q = ŷ**, we evaluate a safety stock policy **q = max(0, ŷ + k·σ₂₈)**.
Under the 14 day horizon constraint, each day is forecast individually 14 days ahead rather than as a summed window.

# 2. Dataset and EDA

**Dataset (1D daily granularity).** One daily dataset (Walmart M5 daily sales: `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) was chosen. Rather than using an external packaged copy from [Hugging Face fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets), daily records are loaded directly from the official [Kaggle M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) CSV files so that item and store hierarchy, scheduled calendar events, state SNAP eligibility, and weekly prices are preserved cleanly for the 14 day audit. `sales_train_validation.csv` (a strict subset) and `sample_submission.csv` (submission template) are excluded.

| Property | Value |
|---|---|
| Series (item × store) | 30,490 = 3,049 items × 10 stores (3 states, 3 categories, 7 departments) |
| Timeline | 2011-01-29 → 2016-05-22, **D = 1,941 days** (calendar verified contiguous; 28 extra future calendar days) |
| Target | units sold per series per day (non-negative integers, max 763) |
| Schema checks | unique series ids, unique (item, store), consecutive day columns aligned with the calendar, no negative / missing / non-integer sales, unique price keys: **all passed** (`results/full/data_validation.json`) |

**Missing vs zero.** The raw file shows 0 for days before an item was first sold in a store. We found that every
unit ever sold falls in a week with a price record (units sold on unpriced days: 0) and
that price records have no gaps after launch (0 unpriced days after the first price).
We therefore treat the days before the first price week as **not listed = missing** (12,299,413 cells),
and zeros after launch as **genuine zero sales**. Missing targets are never filled with zero.

EDA uses **development data only** (2011-01-29 .. 2015-11-10 (1747 days)). On valid days 59.77% of
series-days have zero sales, and the mean is 1.44 units. Daily sales percentiles
(50/75/90/99/99.9) are 0, 1, 4, 17, 53, so demand is extremely skewed and
intermittent. Syntetos–Boylan classes: intermittent: 22,218, lumpy: 5,482, smooth: 1,895, erratic: 861, no sales: 34.


![Total daily units by category (development period); dotted lines = Christmas (stores closed).](figures/eda_total_sales_by_category.png)

*Total daily units by category (development period); dotted lines = Christmas (stores closed).*



![Weekly and yearly profiles: strong weekend peak in all categories; mild month effect.](figures/eda_seasonality.png)

*Weekly and yearly profiles: strong weekend peak in all categories; mild month effect.*



![Units by store and category: FOODS dominates; CA_3 is the largest store.](figures/eda_store_category.png)

*Units by store and category: FOODS dominates; CA_3 is the largest store.*



![Daily-unit distribution (log scale) and share of zero days per department.](figures/eda_distribution_zeros.png)

*Daily-unit distribution (log scale) and share of zero days per department.*



![Number of listed series grows over time (launches); zero share among listed series.](figures/eda_missing_vs_zero.png)

*Number of listed series grows over time (launches); zero share among listed series.*



![Demand classes by ADI (interval between sales) and CV² of non-zero sales.](figures/eda_intermittency.png)

*Demand classes by ADI (interval between sales) and CV² of non-zero sales.*



![Event days relative to the same weekday, and SNAP uplift for FOODS by state.](figures/eda_events_snap.png)

*Event days relative to the same weekday, and SNAP uplift for FOODS by state.*



Event effects (relative to the same weekday): no event: 1.00, religious: 1.01, national: 0.91, cultural: 0.93, sporting: 1.06, christmas: 0.00.
SNAP uplift for FOODS: CA +11.4%, TX +16.7%, WI +30.4%.
These findings motivated the calendar features (weekday, month), the Christmas flag (≈ zero sales) and the
state-specific SNAP flag.

**Preprocessing decisions.** No rows are dropped and no target is imputed. Features need no fitted imputation
(a deterministic short-history fallback, §5). Categorical attributes come from the fixed product catalogue.
Scaling and one-hot encoding are only used in the linear/PCA pipelines and are fitted on training rows inside the pipeline.

# 3. Column availability audit

| column | source | meaning | type | available_for_day_t | transformation_or_lag | justification |
|---|---|---|---|---|---|---|
| id | sales | series key = item_store | static (identifier) | yes | row key only | Identifies the series; not a model input. |
| item_id | sales, prices | product identifier (3,049 levels) | static | yes | not used as a raw feature | Identity is captured by the series' own lag/rolling features; 3,049-level codes would be arbitrary for trees. |
| dept_id | sales | department (7) | static | yes | integer code (trees) / one-hot (linear, PCA pipelines) | Fixed product catalogue attribute. |
| cat_id | sales | category: FOODS, HOBBIES, HOUSEHOLD | static | yes | code / one-hot | Fixed product catalogue attribute. |
| store_id | sales, prices | store (10) | static | yes | code / one-hot | Location identity never changes. |
| state_id | sales | state: CA, TX, WI | static | yes | code / one-hot; selects the SNAP column | Location attribute. |
| d_1 … d_1941 | sales | units sold per day (TARGET) | outcome-like | only days <= t-14 | lags 14,21,28,35,42,364; rolling stats on windows ending at t-14; expanding mean; zero share; days since sale | The target itself; anything on t-13..t is forbidden. |
| date | calendar | calendar date (YYYY-MM-DD) | known-in-advance | yes | day of week, day of month, month, ISO week, weekend flag | Calendar of any future day is known in advance. |
| d | calendar | day index string (d_1 .. d_1969) | known-in-advance | yes | aligns daily sales columns to calendar dates | Fixed sequential day index known in advance. |
| wm_yr_wk | calendar, prices | retail week id | known-in-advance | yes | maps completed weekly prices to calendar days | Retail week schedule is known in advance. |
| weekday | calendar | weekday name (Saturday .. Friday) | known-in-advance | yes | not used (replaced by numerical dow from date) | Redundant with date. |
| wday | calendar | weekday integer (1 .. 7) | known-in-advance | yes | not used (replaced by our 0=Mon dow from date) | Redundant with date. |
| month | calendar | calendar month (1 .. 12) | known-in-advance | yes | month feature for day t | Known calendar property of day t. |
| year | calendar | calendar year (2011 .. 2016) | known-in-advance | yes | not used | Year would force trees to extrapolate to unseen values; trend is carried by recent lags. |
| event_name_1 | calendar | primary holiday / event name | known-in-advance | yes | Christmas closure flag from exact event name | Holidays and major events are scheduled in advance. |
| event_type_1 | calendar | primary event type | known-in-advance | yes | binary indicators for Religious, National, Cultural, Sporting | Published event calendar category. |
| event_name_2 | calendar | secondary holiday / event name | known-in-advance | yes | included in Christmas flag extraction | Overlapping scheduled event name. |
| event_type_2 | calendar | secondary event type | known-in-advance | yes | merged into the 4 binary event type flags | Overlapping event calendar category. |
| snap_CA | calendar | California SNAP food-stamp day flag | known-in-advance | yes | selected for day t when state_id == CA | SNAP benefit schedules are published in advance by each state. |
| snap_TX | calendar | Texas SNAP food-stamp day flag | known-in-advance | yes | selected for day t when state_id == TX | SNAP benefit schedules are published in advance by each state. |
| snap_WI | calendar | Wisconsin SNAP food-stamp day flag | known-in-advance | yes | selected for day t when state_id == WI | SNAP benefit schedules are published in advance by each state. |
| sell_price | prices | weekly average price of item in store | outcome-like (treated conservatively) | only completed price weeks <= t-14 | price of the last completed week at origin; ratio to its 52-week mean; ratio to 4 weeks earlier | A weekly AVERAGE transaction price is partly realised during the week and planned future prices are not documented, so only completed price weeks are used. |
| sales_train_validation.csv | file | Kaggle subset (d_1..d_1913) | not used | - | - | Strict subset of sales_train_evaluation.csv. |
| sample_submission.csv | file | Kaggle submission template | not used | - | - | Submission template not used in this rolling origin pipeline. |

Engineered features (all computed at the forecast origin o = t − 14):

| feature | group | definition | availability |
|---|---|---|---|
| lag_14 … lag_42 | lags | units on t-14, t-21, t-28, t-35, t-42 (same weekday as t) | outcome-like, lagged >= 14 days |
| lag_364 | lags | units on t-364 (same weekday, one year earlier) | outcome-like, lagged 364 days |
| rmean_7/28/56/182 | rolling | mean of listed days in the window ending at t-14 | outcome-like, window ends at origin |
| rstd_28, rmax_28 | rolling | std / max over the 28 days ending t-14 | outcome-like |
| dow_mean_4 | rolling | mean of lag_14, lag_21, lag_28, lag_35 | outcome-like |
| trend_7_56 | rolling | (rmean_7+1)/(rmean_56+1) | outcome-like |
| exp_mean | rolling | mean of all listed days up to t-14 | outcome-like |
| zero_frac_28 | intermittency | share of zero days in the 28 days ending t-14 | outcome-like |
| days_since_sale | intermittency | days from last positive sale to t-14 | outcome-like |
| hist_len | intermittency | number of listed days up to t-14 | derived from listing dates up to origin |
| item_rmean_28 | hierarchy | mean rmean_28 of the same item across stores | outcome-like (other series), at origin |
| store_dept_rmean_28 | hierarchy | mean rmean_28 over the store's department | outcome-like (other series), at origin |
| price_origin, price_rel_364, price_chg_28 | price | completed-week price features | price known at origin |
| dow, dom, month, weekofyear, is_weekend | calendar | properties of day t | known-in-advance |
| ev_* (4), is_christmas, snap | events | event / SNAP flags of day t | known-in-advance |
| store/state/cat/dept codes | static | catalogue attributes | static |

**Price handling.** Future planned prices are not explicitly provided in M5; `sell_price` is a realized weekly average
transaction price. We therefore treat it conservatively as outcome related and restrict price features to the
**last completed price week** at the forecast origin.

# 4. Temporal protocol and exact split

| Quantity | Value |
|---|---|
| D | 1941 days |
| n_test = round(0.10 × D) | round(194.1) = **194** |
| **Test window** | **2015-11-11 → 2016-05-22** |
| Validation window | 2015-05-01 → 2015-11-10 |
| Training targets for validation models | ≤ 2015-04-17 (= validation start − 14) |
| Training targets for final models | ≤ 2015-10-28 (= test start − 14) |
| Training sample | 300,000 rows, seeded uniform sample of valid (series, day) pairs from the 730 days before the cutoff |
| Evaluated validation rows | **5,834,550** (all listed validation days across 30,075 eligible series) |
| Excluded series (validation) | **415**: no listed day before 2015-05-01 |
| Evaluated test rows | **5,909,434** (all listed test days across 30,461 eligible series) |
| Excluded series (test) | **29**: no listed day before 2015-11-11 (launched inside the test window) |

**Final refit cutoff.** To ensure zero target leakage around the first test forecast origin, final models are fitted
strictly on development targets ≤ T − 14. Development days in the final 13 days remain available only as lagged inputs.

**Fixed model, rolling origin.** One model per window is fitted once. For each subsequent target day *t*, lag features are
updated using actual sales up to *t − 14*, mirroring real inventory operations where observations older than two weeks
are known. Hyperparameters, feature definitions, and stocking policies are frozen prior to test scoring.

**Leakage tests** (`tests/test_features_leakage.py`): perturbing all sales and prices after the origin leaves both
constructed features and fitted tree predictions bit identical across tested target days, while perturbing the origin
day itself alters outputs as expected. Additional tests verify calendar day lags, rolling boundaries, completed price
weeks, cutoffs, split alignment, and complete test coverage (30 unit and integration tests passing).

# 5. Feature engineering

38 features in 8 groups:
**lags** (6); **rolling** (9); **intermittency** (3); **hierarchy** (2); **price** (3); **calendar** (5); **events** (6); **static** (4). Rolling statistics come from cumulative sums
evaluated at the origin, so no window can include a day after *t − 14*. The **short-history fallback** is a fixed
rule, not a fitted imputer: a missing lag or rolling value (window before launch) becomes the series' mean up to the origin, or 0 with no history.
`hist_len` exposes the history length to the model. Fallback usage on test rows: 96 rows with no history at the
origin, 787 with < 28 days, 136,318 with < 364 days (lag_364 imputed).
No eligible series was dropped.

**Worked example (real values).** Series `FOODS_3_090_CA_3_evaluation`, target **2016-01-20**, origin **2016-01-06**.
The last 7 known sales were 12-31: 0, 01-01: 0, 01-02: 0, 01-03: 0, 01-04: 0, 01-05: 0, 01-06: 0. Sales on 2016-01-07 .. 2016-01-20 are never read.
Resulting features: lag_14 = 0, lag_21 = 0, lag_28 = 2,
lag_364 = 105, rmean_7 = 0.00, rmean_28 = 1.64,
rstd_28 = 2.50, dow_mean_4 = 0.50, price_origin = 1.00,
dow = 2 (0 = Monday), snap = 0, event flags = 0.
Actual sales on the target day: 55.0.

# 6. Models and benchmarking

All ML models use the **same feature matrix, the same 300,000 training rows, the same
5,834,550 validation rows** (every eligible validation row) and a pre-declared grid of 4–18 configurations each
(`configs/full.yaml`). Seed 42. Forecasts are clipped at 0 for every model. Baselines:
**seasonal naive** ŷ = y[t−14] (same weekday; y[t−7] would be after the origin) and the **28-day moving average**
ending at t−14.

**Boosting models:** AdaBoost (`AdaBoostRegressor`), Gradient Boosting (`GradientBoostingRegressor`), XGBoost, and LightGBM.

## 6.1 Validation (model selection)

| model | val WAPE % | configs | tuning fit s | params |
|---|---|---|---|---|
| LightGBM | 71.82 | 12 | 287.30 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20} |
| PCA + LightGBM | 71.86 | 4 | 132.80 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': None} |
| XGBoost | 74.20 | 6 | 74.90 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 12, 'objective': 'reg:tweedie'} |
| Random Forest | 77.13 | 8 | 373.20 | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 20, 'max_features': 0.33} |
| AdaBoost | 77.52 | 18 | 3658.60 | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'square', 'learning_rate': 0.1} |
| Gradient Boosting | 77.67 | 4 | 2179.00 | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 7, 'learning_rate': 0.1} |
| Moving average (28d to t-14) | 78.40 | 0 |  | {} |
| Decision Tree | 78.94 | 12 | 38.60 | {'max_depth': 12, 'min_samples_leaf': 200} |
| PCA + Ridge | 81.54 | 7 | 3.70 | {'alpha': 1000.0, 'n_components': None} |
| Ridge (no PCA) | 81.56 | 4 | 1.70 | {'alpha': 1000.0} |
| Seasonal naive y[t-14] | 91.32 | 0 |  | {} |


![Validation WAPE (selection). Colour = model family.](figures/benchmark_validation_wape.png)

*Validation WAPE (selection). Colour = model family.*


The selection rule (lowest validation WAPE among ML models) chose **LightGBM** (71.82%).
Count-aware losses won where they were offered: Tweedie for LightGBM and XGBoost. Full tuning log: `results/full/validation/tuning_log.csv`.

## 6.2 Final test results

| model | WAPE % | mae | rmse | bias % | NSC q=ŷ | NSC q=ŷ+kσ | k | fill % q=ŷ | fill % policy |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 71.030 | 0.941 | 2.304 | -22.940 | 1.180 | 1.130 | 0.400 | 53.020 | 66.790 |
| PCA + LightGBM | 71.310 | 0.944 | 2.356 | -28.330 | 1.211 | 1.139 | 0.400 | 50.180 | 64.710 |
| XGBoost | 72.450 | 0.959 | 2.472 | -26.810 | 1.221 | 1.155 | 0.500 | 50.370 | 67.710 |
| Random Forest | 76.820 | 1.017 | 2.225 | -1.290 | 1.159 | 1.146 | 0.200 | 60.950 | 67.410 |
| AdaBoost | 76.980 | 1.019 | 2.246 | -3.130 | 1.170 | 1.155 | 0.200 | 59.950 | 66.520 |
| Gradient Boosting | 77.160 | 1.022 | 2.258 | -2.780 | 1.171 | 1.155 | 0.200 | 60.030 | 66.640 |
| Moving average (28d to t-14) | 77.530 | 1.027 | 2.334 | -1.810 | 1.172 | 1.166 | 0.100 | 60.330 | 63.560 |
| Decision Tree | 78.190 | 1.035 | 2.334 | -2.420 | 1.185 | 1.169 | 0.200 | 59.690 | 66.260 |
| Ridge (no PCA) | 80.040 | 1.060 | 2.520 | -5.730 | 1.229 | 1.221 | 0.200 | 57.120 | 63.460 |
| PCA + Ridge | 80.050 | 1.060 | 2.520 | -5.730 | 1.229 | 1.221 | 0.200 | 57.110 | 63.450 |
| Seasonal naive y[t-14] | 91.830 | 1.216 | 2.899 | -1.130 | 1.383 | 1.378 | 0.200 | 53.520 | 59.740 |


![Final test WAPE across models.](figures/benchmark_test_wape.png)

*Final test WAPE across models.*


![Validation vs test WAPE: model ranking generalizes consistently to test.](figures/val_vs_test_wape.png)

*Validation vs test WAPE: model ranking generalizes consistently to test.*


**Findings.**

* **LightGBM** achieves the lowest test WAPE: 71.03%, against 77.53% for the best
  baseline (Moving average (28d to t-14)), a 6.5 percentage point
  improvement. Validation and test rankings align strongly (Spearman rank correlation 0.99).
* Absolute WAPE remains high across all models because the median product store day has zero demand, making single unit
  fluctuations inherently noisy at daily granularity (see §8.3).
* The **moving average baseline is competitive** (77.53%). Worse than it on test: Decision Tree, Ridge (no PCA), PCA + Ridge. Better by less than 1 pp: Random Forest, AdaBoost, Gradient Boosting. Only the Tweedie loss boosters (LightGBM, XGBoost, PCA+LightGBM) beat it clearly.
* **AdaBoost tuning sensitivity:** tuning base tree depth, loss function (`square`), and learning rate (`0.1`) stabilizes
  AdaBoost at 76.98% test WAPE (bias -3.13%), comparable to Random Forest and Gradient Boosting.
* **Random Forest achieves the lowest RMSE** (2.225) rather than the lowest WAPE. Squared error models
  estimate the conditional mean, whereas WAPE rewards predictions closer to the conditional median on skewed zero heavy demand.
* **Bias vs stocking cost:** LightGBM under forecasts total demand by 22.94% (bias
  -22.94%), whereas the sklearn tree ensembles are nearly unbiased (Random Forest -1.29%).
  Because shortages cost twice excess units (`c_u = 2, c_o = 1`), under forecasting raises unbuffered stocking cost: with **q = ŷ**, Random Forest achieves the lowest
  test NSC (1.1587 vs 1.1801 for LightGBM). Applying the safety stock policy
  brings LightGBM to the lowest NSC overall (1.1299), offsetting the under forecast bias (§7).

## 6.3 PCA pipelines

The 23 numeric features (lags, rolling statistics, intermittency, hierarchy, price) are
log1p-transformed, standardised and projected with PCA, all **fitted on training rows only, inside the pipeline**.
Calendar and catalogue codes are not put through PCA: they are one-hot encoded for Ridge, or passed through for LightGBM. Rotating 0/1 indicators
of unordered categories has no meaningful variance structure. The **same regressor without PCA** (same rows,
same hyperparameters) is the controlled comparison.

| component | explained % | cumulative % |
|---|---|---|
| 1.00 | 54.94 | 54.94 |
| 2.00 | 6.44 | 61.38 |
| 3.00 | 6.25 | 67.64 |
| 4.00 | 4.96 | 72.60 |
| 5.00 | 4.02 | 76.62 |
| 6.00 | 3.34 | 79.96 |
| 7.00 | 3.10 | 83.06 |
| 8.00 | 2.55 | 85.61 |
| 9.00 | 2.39 | 88.00 |
| 10.00 | 1.98 | 89.98 |

| model | k | val WAPE % | fit_s |
|---|---|---|---|
| PCA + Ridge | 3 | 91.52 | 0.51 |
| PCA + Ridge | 5 | 92.66 | 0.49 |
| PCA + Ridge | 8 | 88.19 | 0.60 |
| PCA + Ridge | 12 | 88.01 | 0.53 |
| PCA + Ridge | 16 | 85.13 | 0.51 |
| PCA + Ridge | 20 | 82.75 | 0.53 |
| PCA + Ridge | all (23) | 81.54 | 0.53 |
| PCA + LightGBM | 5 | 74.88 | 27.08 |
| PCA + LightGBM | 10 | 73.43 | 29.88 |
| PCA + LightGBM | 16 | 72.21 | 33.74 |
| PCA + LightGBM | all (23) | 71.86 | 42.14 |


![Left: explained variance (training rows). Right: validation WAPE vs number of components; dotted = same regressor without PCA.](figures/pca_analysis.png)

*Left: explained variance (training rows). Right: validation WAPE vs number of components; dotted = same regressor without PCA.*

**Top principal component loadings (PC1 to PC5 over the 23 numeric features):**

| feature | PC1 | PC2 | PC3 | PC4 | PC5 |
|---|---|---|---|---|---|
| lag_14 | +0.22 | +0.22 | -0.13 | +0.01 | +0.09 |
| lag_21 | +0.22 | +0.04 | -0.01 | +0.05 | -0.03 |
| lag_28 | +0.22 | -0.04 | +0.04 | +0.07 | -0.13 |
| lag_35 | +0.22 | -0.09 | +0.06 | +0.08 | -0.17 |
| lag_42 | +0.21 | -0.12 | +0.08 | +0.07 | -0.15 |
| lag_364 | +0.18 | -0.16 | +0.10 | -0.03 | +0.24 |
| rmean_7 | +0.26 | +0.19 | -0.11 | +0.00 | +0.13 |
| rmean_28 | +0.28 | +0.01 | +0.00 | +0.04 | -0.03 |
| rmean_56 | +0.27 | -0.08 | +0.05 | +0.04 | -0.05 |
| rmean_182 | +0.26 | -0.14 | +0.08 | +0.02 | +0.07 |
| rstd_28 | +0.26 | +0.04 | -0.03 | +0.03 | -0.06 |
| rmax_28 | +0.25 | +0.08 | -0.04 | +0.03 | -0.12 |
| dow_mean_4 | +0.27 | +0.04 | -0.02 | +0.06 | -0.07 |
| trend_7_56 | +0.02 | +0.59 | -0.36 | -0.09 | +0.45 |
| exp_mean | +0.25 | -0.17 | +0.09 | +0.01 | +0.23 |
| zero_frac_28 | -0.25 | -0.08 | +0.04 | +0.08 | +0.19 |
| days_since_sale | -0.17 | -0.37 | +0.19 | +0.07 | +0.31 |
| hist_len | +0.02 | +0.01 | +0.09 | +0.78 | +0.42 |
| item_rmean_28 | +0.25 | -0.07 | +0.03 | -0.02 | +0.08 |
| store_dept_rmean_28 | +0.13 | -0.16 | +0.06 | -0.28 | +0.36 |
| price_origin | -0.10 | +0.22 | +0.02 | +0.49 | -0.34 |
| price_rel_364 | -0.00 | +0.34 | +0.61 | -0.08 | +0.00 |
| price_chg_28 | +0.00 | +0.33 | +0.61 | -0.13 | +0.05 |


**Interpretation.** PC1 alone explains 54.94% of the numeric variance. It is
essentially the overall sales level, because lags and rolling means are highly correlated. 7 is the smallest number of
components that explains at least 80% (79.96% with 6, 83.06% with 7). Yet
**accuracy falls steadily as components are dropped** (PCA+Ridge from 81.56% with all components to
91.52% with 3). The
low-variance directions still carry predictive signal (e.g. zero-share, recency, price changes). With all components, PCA is a pure
rotation. Ridge's L2 penalty is rotation-invariant, so in exact arithmetic PCA+Ridge and Ridge give the same predictions. We checked
the predictions directly, not only the WAPEs: on the validation rows they correlate at 0.99999, with a mean absolute difference of
0.0050 units (largest 0.26). We attribute the small remaining differences to 32-bit floating-point arithmetic. For LightGBM, PCA
hurts slightly (test 71.31% vs 71.03%): trees split on one axis at
a time, and rotated components mix features that were individually informative. **Conclusion:** dimensionality reduction does not pay
off here. The feature set is already small (38 columns), so there is no curse of dimensionality to remove.

## 6.4 Supporting metric: WRMSSE (official M5 metric)

In addition to bottom level WAPE and NSC, we report **WRMSSE**, the official M5 competition metric. It averages the scaled RMSE over 12
aggregation levels (total → state → store → category → … → item × store), weighted by dollar sales, measuring how accurately forecasts aggregate
across the retail hierarchy. **WAPE remains the primary selection criterion**; WRMSSE is evaluated for diagnostic comparison without altering model selection. Implementation: `rsp.metrics.wrmsse`.

**Rolling protocol note:** each day is forecast 14 days ahead across the same eligible series and 194 day window (scale and dollar
weights computed strictly from pre-window history), so values differ from the single origin 28 day Kaggle competition leaderboard.

| model | val WAPE % | test WAPE % | val WRMSSE | test WRMSSE | val bias % | test bias % |
|---|---|---|---|---|---|---|
| Gradient Boosting | 77.674 | 77.160 | 0.703 | 0.816 | -2.501 | -2.778 |
| Random Forest | 77.131 | 76.818 | 0.703 | 0.833 | -2.304 | -1.287 |
| Decision Tree | 78.939 | 78.194 | 0.731 | 0.878 | -2.629 | -2.425 |
| AdaBoost | 77.520 | 76.982 | 0.748 | 0.902 | -2.491 | -3.127 |
| Ridge (no PCA) | 81.557 | 80.043 | 0.823 | 0.932 | -5.685 | -5.726 |
| PCA + Ridge | 81.543 | 80.047 | 0.822 | 0.932 | -5.679 | -5.732 |
| Moving average (28d to t-14) | 78.397 | 77.529 | 1.000 | 1.155 | -0.971 | -1.813 |
| Seasonal naive y[t-14] | 91.319 | 91.831 | 0.973 | 1.173 | -0.631 | -1.130 |
| LightGBM | 71.816 | 71.026 | 1.617 | 1.416 | -28.625 | -22.942 |
| XGBoost | 74.200 | 72.447 | 1.678 | 1.605 | -30.034 | -26.810 |
| PCA + LightGBM | 71.859 | 71.311 | 1.544 | 1.668 | -26.535 | -28.333 |


![Test WRMSSE on the project protocol (supporting metric).](figures/benchmark_test_wrmsse.png)

*Test WRMSSE on the project protocol (supporting metric).*


**Findings.** The metric changes the ranking completely. Gradient Boosting has the best test WRMSSE (0.816).
Models that beat both naive baselines (≤ 1.155): AdaBoost, Decision Tree, Gradient Boosting, PCA + Ridge, Random Forest, Ridge (no PCA). Models that do **not**: LightGBM, PCA + LightGBM, XGBoost, including
LightGBM, the best model on WAPE (test WRMSSE 1.416). The main reason is **aggregate bias**: the Tweedie boosters
under-forecast total demand strongly (validation bias of LightGBM -28.6%, test -22.94%).
At item level this costs little WAPE, but the small daily shortfalls add up across thousands of items, and the upper WRMSSE levels
(total, state, store) punish exactly that. The almost unbiased sklearn trees score well on WRMSSE. This was already visible on
validation (validation WRMSSE of LightGBM: 1.617), and nothing was re-selected after the test.
**Take-away:** a WAPE-optimal item forecaster is not automatically a good forecaster of totals. If WRMSSE (or store-level planning) were the
target, model selection and a bias correction would have to be chosen on validation WRMSSE.


# 7. Metrics and stock policies

* **WAPE** = Σ|y − ŷ| / Σ|y|, pooled over all evaluated rows, displayed as a percentage. A zero denominator returns
  NaN (tested) instead of using an epsilon. Per-group WAPEs in §8 are *subgroup* summaries, not the headline metric.
* Supporting metrics: MAE, RMSE, bias = Σ(ŷ − y)/Σy, fill rate = Σmin(y, q)/Σy.
* **NSC (Normalized Stocking Cost):**
  NSC = (c_u·Σmax(y − q, 0) + c_o·Σmax(q − y, 0)) / Σy; equivalently row cost = c_u·max(y − q, 0) + c_o·max(q − y, 0),
  with c_u = 2.0, c_o = 1.0. Notice that when c_u = c_o = 1 and q = ŷ, NSC reduces exactly to WAPE.

**Policies.** Baseline **q = ŷ** (exact equality, asserted in code and tests). Policy **q = max(0, ŷ + k·σ₂₈)**, where σ₂₈ is the series'
28-day standard deviation at the origin. k is chosen per model **on validation** from [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5] and then frozen.
Stock quantities `q` are evaluated on continuous scales (32 bit floating point, without integer rounding) so that `q = ŷ` stays strictly identical to the point forecast.
Rationale (newsvendor): with c_u > c_o the cost-minimising stock is a demand quantile above the mean.

| model | val_wape | k | val cost q=ŷ | val cost policy |
|---|---|---|---|---|
| LightGBM | 0.7182 | 0.4000 | 1.2204 | 1.1461 |
| PCA + LightGBM | 0.7186 | 0.4000 | 1.2106 | 1.1458 |
| XGBoost | 0.7420 | 0.5000 | 1.2632 | 1.1776 |
| Random Forest | 0.7713 | 0.2000 | 1.1685 | 1.1550 |
| AdaBoost | 0.7752 | 0.2000 | 1.1752 | 1.1621 |
| Gradient Boosting | 0.7767 | 0.2000 | 1.1776 | 1.1618 |
| Moving average (28d to t-14) | 0.7840 | 0.1000 | 1.1808 | 1.1752 |
| Decision Tree | 0.7894 | 0.2000 | 1.1972 | 1.1813 |
| PCA + Ridge | 0.8154 | 0.2000 | 1.2515 | 1.2424 |
| Ridge (no PCA) | 0.8156 | 0.2000 | 1.2518 | 1.2426 |
| Seasonal naive y[t-14] | 0.9132 | 0.2000 | 1.3729 | 1.3703 |


![Choosing k on validation (NSC).](figures/policy_k_selection.png)

*Choosing k on validation (NSC).*

**Cost-ratio sensitivity (test; k chosen on validation for each ratio):**

| model | c_u/c_o | k (val) | test cost q=ŷ | test cost policy |
|---|---|---|---|---|
| LightGBM | 0.5 | 0.0000 | 0.4753 | 0.4753 |
| LightGBM | 1.0 | 0.0000 | 0.7103 | 0.7103 |
| LightGBM | 2.0 | 0.4000 | 1.1801 | 1.1299 |
| LightGBM | 4.0 | 1.0000 | 2.1198 | 1.6620 |
| LightGBM | 9.0 | 1.5000 | 4.4690 | 2.4393 |
| Random Forest | 0.5 | 0.0000 | 0.5729 | 0.5729 |
| Random Forest | 1.0 | 0.0000 | 0.7682 | 0.7682 |
| Random Forest | 2.0 | 0.2000 | 1.1587 | 1.1463 |
| Random Forest | 4.0 | 0.8000 | 1.9398 | 1.6614 |
| Random Forest | 9.0 | 1.5000 | 3.8924 | 2.4089 |
| Moving average (28d to t-14) | 0.5 | 0.0000 | 0.5769 | 0.5769 |
| Moving average (28d to t-14) | 1.0 | 0.0000 | 0.7753 | 0.7753 |
| Moving average (28d to t-14) | 2.0 | 0.1000 | 1.1720 | 1.1657 |
| Moving average (28d to t-14) | 4.0 | 0.8000 | 1.9654 | 1.7135 |
| Moving average (28d to t-14) | 9.0 | 1.5000 | 3.9490 | 2.5073 |

For the preferred model, the policy lowers the test NSC from 1.1801
to 1.1299 (4.3% lower) and raises the fill rate from
53.02% to 66.79%. When shortages are not more expensive than excess
(c_u/c_o ≤ 1), validation selects k = 0, so the policy reduces to the baseline, as expected. The higher the
shortage cost, the larger the selected k. The official setting is c_u/c_o = 2; the other ratios are a sensitivity check only.

# 8. Additional Analyses and Visualizations

## 8.1 Feature Analysis and Ablation (Activity A)

**Question.** Which feature groups drive accuracy, and is this consistent across models?
**Experiment.** Every ML model (validation-selected hyperparameters) was retrained on the same seeded
100,000-row training sample with (a) all features, (b) one group removed, (c) only lags + rolling. Each was scored
on all validation days of a seeded subset of 10,000 series (90 runs).
Δ = WAPE(variant) − WAPE(full), in percentage points. Positive Δ means the group helped.

| feature_set | Decision Tree | Random Forest | AdaBoost | Gradient Boosting | XGBoost | LightGBM | Ridge (no PCA) | PCA + Ridge | PCA + LightGBM |
|---|---|---|---|---|---|---|---|---|---|
| full | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| minus_lags | -0.04 | +0.17 | +0.34 | +0.11 | +0.38 | +0.46 | +0.20 | +0.20 | -0.03 |
| minus_rolling | +2.85 | +1.78 | +2.58 | +1.41 | +1.89 | +0.76 | +7.56 | +7.56 | +0.64 |
| minus_intermittency | -0.02 | -0.38 | -0.08 | +0.04 | -1.20 | -1.26 | +6.00 | +6.00 | +0.08 |
| minus_hierarchy | -0.01 | -0.01 | +0.04 | +0.19 | +0.30 | -0.52 | +0.11 | +0.11 | -0.14 |
| minus_price | +0.01 | -0.00 | -0.03 | +0.01 | -0.13 | -0.31 | +0.17 | +0.17 | -0.21 |
| minus_calendar | +0.12 | +0.58 | +0.42 | +0.31 | +0.11 | +0.11 | +0.09 | +0.09 | +0.44 |
| minus_events | +0.00 | -0.03 | +0.06 | -0.05 | +0.07 | -0.28 | -0.02 | -0.02 | -0.09 |
| minus_static | -0.01 | -0.03 | -0.01 | -0.01 | +0.22 | -0.18 | -0.02 | -0.02 | +0.24 |
| only_lags_rolling | +0.11 | +0.36 | +0.70 | +0.71 | +0.73 | +0.97 | +5.87 | +5.87 | +0.69 |


![Ablation: change in validation WAPE (pp) when a group is removed.](figures/ablation_heatmap.png)

*Ablation: change in validation WAPE (pp) when a group is removed.*


Built-in importance of the final tree models, summed by group (% of total; impurity/gain based, so only indicative):

| group | adaboost | decision_tree | gradient_boosting | lightgbm | random_forest | xgboost |
|---|---|---|---|---|---|---|
| calendar | 4.5 | 0.5 | 2.9 | 7.0 | 2.0 | 6.7 |
| events | 0.4 | 0.1 | 0.3 | 0.6 | 0.2 | 12.8 |
| hierarchy | 3.8 | 0.1 | 1.2 | 6.7 | 1.0 | 2.9 |
| intermittency | 3.7 | 0.1 | 1.2 | 7.2 | 1.1 | 5.3 |
| lags | 8.5 | 1.4 | 8.0 | 3.4 | 6.3 | 4.5 |
| price | 1.2 | 0.0 | 0.6 | 5.4 | 0.6 | 4.0 |
| rolling | 77.8 | 97.7 | 85.6 | 67.3 | 88.5 | 58.7 |
| static | 0.2 | 0.0 | 0.1 | 2.3 | 0.4 | 5.1 |


![Built-in importance by feature group.](figures/importance_by_group.png)

*Built-in importance by feature group.*


**Interpretation.**

* **Rolling statistics are the most important group for every model** (median Δ +1.89 pp when removed;
  +7.56 pp for Ridge). Smoothed recent levels are the best predictor of intermittent demand.
* **Calendar** features cost little when removed (median +0.12 pp), even though EDA shows a strong weekday
  pattern. The pattern is still available without them: every lag (14, 21, 28, 35, 42, 364 days) is a whole number of weeks, so it
  falls on the same weekday as the target, and `dow_mean_4` (rolling group) is a same-weekday average. Removing the calendar group
  therefore removes the weekday *columns*, not the weekday *information*.
* **Raw lags add little once rolling statistics exist** (median +0.20 pp). The two groups are redundant, not unimportant.
* **Intermittency** features are essential for the linear models (+6.00 pp for Ridge) but
  not for trees, which can build such non-linear summaries themselves (for LightGBM and XGBoost, removing them even lowered WAPE in this single run:
  -1.26 / -1.20 pp).
* Hierarchy, price, events and static groups each change WAPE by at most 0.52 pp for any model. Some removals even help slightly (negative Δ).
  Differences of this size are within run-to-run noise, so we do not claim they matter.
* Lags + rolling alone lose +0.71 pp (median), so the other groups together are useful.

**Limitations.** The ablation uses a 100,000-row sample and a 10,000-series validation subset, and each configuration was run once with a single
seed. Built-in importances are biased towards high-cardinality continuous features.

## 8.2 Model Efficiency and Scaling (Activity C)

**Question.** What does each model cost to tune, train, run and store, and does the extra cost buy accuracy?
**Setup.** 12th Gen Intel(R) Core(TM) i5-12450H, 12 logical CPUs, 14.6 GB RAM, no GPU.
Multi-threaded libraries used 12 threads; sklearn DT/AdaBoost/GBR and Ridge are single-threaded by design. Timing:
time.perf_counter wall clock; warm-up call excluded; median of repeats; inference measured on 200,000 fixed validation rows, 5 repeats.
Tuning time = sum of grid fits on the 300k sample; final fit = one refit with frozen parameters.

| model | threads | configs | tuning s | final fit s | infer s /100k rows | size MB | val WAPE % | test WAPE % |
|---|---|---|---|---|---|---|---|---|
| Decision Tree | 1 | 12 | 38.56 | 5.41 | 0.01 | 0.05 | 78.94 | 78.19 |
| Random Forest | 8 | 8 | 373.16 | 39.54 | 0.41 | 67.05 | 77.13 | 76.82 |
| AdaBoost | 1 | 18 | 3658.56 | 599.52 | 1.30 | 4.72 | 77.52 | 76.98 |
| Gradient Boosting | 1 | 4 | 2178.96 | 680.61 | 0.38 | 0.52 | 77.67 | 77.16 |
| XGBoost | 8 | 6 | 74.92 | 20.51 | 0.45 | 30.03 | 74.20 | 72.45 |
| LightGBM | 8 | 12 | 287.30 | 50.53 | 2.34 | 42.04 | 71.82 | 71.03 |
| Ridge (no PCA) | 1 | 4 | 1.71 | 0.85 | 0.11 | 0.00 | 81.56 | 80.04 |
| PCA + Ridge | 1 | 7 | 3.70 | 0.76 | 0.12 | 0.01 | 81.54 | 80.05 |
| PCA + LightGBM | 8 | 4 | 132.85 | 86.53 | 2.41 | 42.41 | 71.86 | 71.31 |
| Seasonal naive y[t-14] | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 91.32 | 91.83 |
| Moving average (28d to t-14) | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 78.40 | 77.53 |

Model complexity (trees and total nodes; Ridge: parameter coefficients):

| model | n_trees | total_nodes | n_coefficients |
|---|---|---|---|
| Decision Tree | 1 | 741 | - |
| Random Forest | 150 | 975,758 | - |
| AdaBoost | 100 | 68,272 | - |
| Gradient Boosting | 200 | 6,794 | - |
| XGBoost | 400 | 917,948 | - |
| LightGBM | 400 | 818,000 | - |
| Ridge (no PCA) | 0 | 0 | 156 |
| PCA + Ridge | 0 | 0 | 156 |
| PCA + LightGBM | 400 | 818,000 | - |


![Accuracy vs training and inference cost (log scale); dotted = baselines.](figures/efficiency_tradeoff.png)

*Accuracy vs training and inference cost (log scale); dotted = baselines.*

**Training-size scaling** (validation WAPE % on the analysis subset | fit seconds):

| model | 25000 rows: WAPE % | 100000 rows: WAPE % | 300000 rows: WAPE % | 1000000 rows: WAPE % | 3000000 rows: WAPE % | 25000 rows: fit s | 100000 rows: fit s | 300000 rows: fit s | 1000000 rows: fit s | 3000000 rows: fit s |
|---|---|---|---|---|---|---|---|---|---|---|
| AdaBoost | 77.73 | 77.71 | 77.49 | 77.63 | 78.01 | 22.40 | 117.30 | 353.80 | 2409.20 | 4120.60 |
| Decision Tree | 81.13 | 80.05 | 79.12 | 78.46 | 78.30 | 0.20 | 1.00 | 3.90 | 23.20 | 40.60 |
| Gradient Boosting | 79.59 | 78.85 | 77.94 | 77.95 | 77.60 | 27.40 | 131.50 | 728.20 | 1630.30 | 4800.10 |
| LightGBM | 74.75 | 73.05 | 72.25 | 73.22 | 74.45 | 21.90 | 31.30 | 89.50 | 49.40 | 80.70 |
| PCA + LightGBM | 77.83 | 73.92 | 72.35 | 73.56 | 74.76 | 26.30 | 35.60 | 103.80 | 55.80 | 112.50 |
| PCA + Ridge | 80.94 | 81.40 | 81.28 | 81.56 |  | 0.10 | 0.30 | 0.90 | 1.70 |  |
| Random Forest | 78.30 | 77.92 | 77.51 | 77.35 | 77.39 | 1.70 | 9.30 | 35.90 | 175.70 | 443.00 |
| Ridge (no PCA) | 80.94 | 81.40 | 81.28 | 81.54 |  | 0.00 | 0.20 | 0.70 | 1.40 |  |
| XGBoost | 76.34 | 74.23 | 74.07 | 74.49 | 75.41 | 4.70 | 8.60 | 21.90 | 29.90 | 84.40 |


![Fit time and accuracy vs training-set size.](figures/efficiency_scaling.png)

*Fit time and accuracy vs training-set size.*


**Interpretation.**

* **The most accurate model is also cheap.** LightGBM fits in 50.5 s, predicts 100k rows in 2.34 s and is 42.0 MB.
* **Slowest to train:** Gradient Boosting (681 s per fit, 2179 s of tuning; threads used: 1). **Largest on disk:** Random Forest (67 MB). **Least accurate:** Ridge (no PCA) (validation WAPE 81.56%).
* Ridge is almost free, but it is 9.0 pp worse than LightGBM on test.
* **Data size** (validation WAPE change from the main 300,000-row sample to the largest size that fitted): Decision Tree -0.82 pp at 3,000,000 rows; Random Forest -0.11 pp at 3,000,000 rows; AdaBoost +0.53 pp at 3,000,000 rows; Gradient Boosting -0.34 pp at 3,000,000 rows; XGBoost +1.34 pp at 3,000,000 rows; LightGBM +2.21 pp at 3,000,000 rows; Ridge (no PCA) +0.26 pp at 1,000,000 rows; PCA + Ridge +0.28 pp at 1,000,000 rows; PCA + LightGBM +2.41 pp at 3,000,000 rows.
* **Skipped due to memory budget:** Ridge (no PCA) at 3,000,000 rows (projected fit memory 4,037 MB > laptop budget 3,500 MB (from 1,201 MB at 1,000,000 rows)); PCA + Ridge at 3,000,000 rows (projected fit memory 4,054 MB > laptop budget 3,500 MB (from 1,207 MB at 1,000,000 rows)).


**Memory profiling.** Each scaling fit runs in an isolated subprocess (`rsp.analysis.memprobe`), where `fit_peak_mb` measures
the peak resident memory delta during fitting (Linux `VmHWM`). Fits whose projected memory exceeds the
3,500 MB budget are skipped and logged.

**Limitations.** Wall clock timings depend on thread count and system background load; each scaling point runs once with a fixed seed.

## 8.3 Error Analysis (Activity E)

**Question.** Where, and in which direction, do models err, and are error patterns shared across architectures?
Groups are defined from development history before each window cutoff: **demand level** = quintile of historical mean daily sales;
**day class** = zero demand day, spike day (y > mean + 3·sd and y ≥ 3), or normal. Validation analysis guided development, while the
test analysis below is descriptive.

| model | WAPE % | % err from over | % err from under | % rows over | % err on zero days | mean ŷ on zero days | WAPE spike days % | % under on spikes |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 71.00 | 33.80 | 66.20 | 66.60 | 22.30 | 0.36 | 77.10 | 99.90 |
| PCA + LightGBM | 71.30 | 30.10 | 69.90 | 65.70 | 20.70 | 0.33 | 78.60 | 99.90 |
| XGBoost | 72.40 | 31.50 | 68.50 | 66.30 | 21.80 | 0.36 | 79.50 | 100.00 |
| Random Forest | 76.80 | 49.20 | 50.80 | 69.30 | 35.00 | 0.61 | 72.40 | 99.80 |
| AdaBoost | 77.00 | 48.00 | 52.00 | 68.90 | 34.40 | 0.60 | 73.00 | 99.80 |
| Gradient Boosting | 77.20 | 48.20 | 51.80 | 68.80 | 34.60 | 0.60 | 73.00 | 99.80 |
| Moving average (28d to t-14) | 77.50 | 48.80 | 51.20 | 61.50 | 32.50 | 0.57 | 71.70 | 99.60 |
| Decision Tree | 78.20 | 48.40 | 51.60 | 68.80 | 33.90 | 0.60 | 72.50 | 99.70 |
| Ridge (no PCA) | 80.00 | 46.40 | 53.60 | 46.50 | 28.30 | 0.51 | 72.60 | 99.70 |
| PCA + Ridge | 80.00 | 46.40 | 53.60 | 46.50 | 28.30 | 0.51 | 72.60 | 99.70 |
| Seasonal naive y[t-14] | 91.80 | 49.40 | 50.60 | 25.20 | 25.60 | 0.53 | 70.50 | 97.30 |

The subgroup tables below display five representative models across families (full error profiles across all 11 models appear above and in the heatmaps below).

**Test WAPE (%) by demand level** (quintiles of historical mean daily sales):

| group | n_rows | sum_actual | LightGBM | Random Forest | Decision Tree | Ridge (no PCA) | Moving average (28d to t-14) |
|---|---|---|---|---|---|---|---|
| Q1 (<0.22/day) | 1,181,460 | 218,470 | 108.9 | 156.2 | 153.0 | 135.2 | 149.6 |
| Q2 (0.22-0.44) | 1,181,460 | 445,273 | 110.7 | 134.4 | 134.5 | 117.3 | 131.2 |
| Q3 (0.44-0.80) | 1,181,072 | 782,516 | 100.1 | 109.2 | 109.9 | 106.5 | 108.4 |
| Q4 (0.80-1.63) | 1,181,848 | 1,407,352 | 83.2 | 87.0 | 87.9 | 91.8 | 88.1 |
| Q5 (>1.63/day) | 1,181,460 | 4,970,603 | 57.8 | 60.2 | 62.1 | 66.8 | 61.7 |

**By day class:**

| group | n_rows | sum_actual | LightGBM | Random Forest | Decision Tree | Ridge (no PCA) | Moving average (28d to t-14) |
|---|---|---|---|---|---|---|---|
| normal | 2,357,184 | 7,059,532 | 52.8 | 47.5 | 49.4 | 55.8 | 50.3 |
| spike (>mean+3sd) | 98,128 | 766,078 | 77.1 | 72.4 | 72.5 | 72.6 | 71.7 |
| zero demand | 3,454,122 | 0 |  |  |  |  |  |

**By category:**

| group | n_rows | sum_actual | LightGBM | Random Forest | Decision Tree | Ridge (no PCA) | Moving average (28d to t-14) |
|---|---|---|---|---|---|---|---|
| FOODS | 2,783,900 | 5,190,706 | 66.4 | 70.8 | 72.5 | 74.9 | 71.8 |
| HOBBIES | 1,096,100 | 762,557 | 91.2 | 104.7 | 104.9 | 106.1 | 103.9 |
| HOUSEHOLD | 2,029,434 | 1,872,347 | 75.5 | 82.1 | 83.1 | 83.6 | 82.8 |

**By history length at the origin:**

| group | n_rows | sum_actual | LightGBM | Random Forest | Decision Tree | Ridge (no PCA) | Moving average (28d to t-14) |
|---|---|---|---|---|---|---|---|
| none | 96 | 56 | 108.9 | 126.0 | 124.1 | 100.0 | 100.0 |
| 1-27 d | 691 | 509 | 94.2 | 105.9 | 107.6 | 168.2 | 104.7 |
| 28-181 d | 22,154 | 23,210 | 82.2 | 89.2 | 90.0 | 106.0 | 90.8 |
| 182-363 d | 113,377 | 105,348 | 83.5 | 91.3 | 91.8 | 102.3 | 92.0 |
| >=364 d | 5,773,116 | 7,696,487 | 70.8 | 76.6 | 78.0 | 79.7 | 77.3 |


![Error split into over- and under-prediction (test).](figures/errors_test_over_under.png)

*Error split into over- and under-prediction (test).*


![WAPE by demand level (test).](figures/errors_test_by_demand_level.png)

*WAPE by demand level (test).*


![WAPE by store (test).](figures/errors_test_by_store_id.png)

*WAPE by store (test).*


![WAPE by day class (test).](figures/errors_test_by_day_class.png)

*WAPE by day class (test).*


![Daily pooled WAPE over the test window; dotted = event days.](figures/errors_test_daily.png)

*Daily pooled WAPE over the test window; dotted = event days.*


![Mean residual by actual demand (test).](figures/errors_test_residual_vs_actual.png)

*Mean residual by actual demand (test).*


![Correlation of residuals between models (test, seeded 1M-row sample).](figures/errors_test_residual_correlation.png)

*Correlation of residuals between models (test, seeded 1M-row sample).*


**Interpretation.**

* **Direction.** LightGBM over-predicts on 66.58% of rows (small positive forecasts on
  the many zero/low days), yet 66.15% of its absolute error *volume* comes from under-prediction:
  a few large misses on high-demand days. Residuals turn increasingly negative as actual demand grows (residual-vs-actual plot),
  which is the typical shrinkage of point forecasts towards the conditional mean.
* **Zero-demand days** account for 22.29% of LightGBM's absolute error (mean ŷ on those days
  0.36). **Spike days** have WAPE 77.05% and are
  99.92% under-predicted. Spikes are not predictable from information available 14 days earlier.
  On zero-demand rows WAPE itself is **undefined** (Σy = 0, shown blank in the table), so we use the share of total error instead.
* **Demand level** is the strongest driver of relative error: WAPE falls from 109% in the lowest quintile to
  58% in the highest. Sparse series are intrinsically noisy relative to their volume.
* **Category / store.** FOODS has the lowest WAPE (66.4%), and HOBBIES/HOUSEHOLD are higher
  (91.2% / 75.5%), in line with their lower volumes and
  higher intermittency. Store WAPE ranges from 65.1% (CA_3) to 83.0% (CA_4).
* **New items** (little history at the origin) have the highest errors. The fallback keeps them evaluable but uninformed.
  For rows with no history at all, the simple baseline (which predicts 0) does better than the ML models.
* **Shared vs model-specific.** Residuals of the ML models are highly correlated (median pairwise correlation
  0.90), so the models fail on the **same** rows (spikes, launches, closures). Model choice mostly changes the bias
  level, not which rows are hard: the Tweedie boosters under-forecast (PCA + LightGBM bias -28.33%), while the sklearn
  tree models are close to unbiased (Decision Tree -2.42%, Random Forest -1.29%, AdaBoost -3.13%, Gradient Boosting -2.78%).
* **Christmas** (stores closed, near-zero actual sales) makes daily WAPE explode, because the denominator is a handful of units. There
  the comparison is about over-stocking in units. Actual sales were 14 units over 30,461 series.
  Total forecasts: XGBoost 6, LightGBM 246, PCA+LightGBM 177, vs Gradient Boosting
  21,153, Random Forest 33,545, AdaBoost 35,184, Decision Tree 34,424
  and the moving average 36,714. The Tweedie boosters learned the known-in-advance Christmas flag from only 2
  Christmas days in the 730-day training window; the other models only partly (Gradient Boosting) or not at all. Other event days are only slightly harder than regular days.
  Weekends have the lowest WAPE (highest volumes). The hardest single series are mostly high-volume FOODS items
  (`results/full/analysis/errors/test/hardest_series.csv`; the top series alone carries 0.22% of the absolute error).

These are associations, not causal claims. Possible causes (promotions not in the data, stock-outs recorded as zero sales,
local events) cannot be verified with the available columns.

# 9. User interface

A Streamlit dashboard ([app/streamlit_app.py](https://github.com/Shiva0025/Retail_Stock_Planning/blob/main/app/streamlit_app.py)) reads directly from saved pipeline artifacts and loads trained checkpoints without triggering model retraining. No online web deployment is hosted; run locally from the repository root after downloading artifacts (`python scripts/get_artifacts.py --download`):

`streamlit run app/streamlit_app.py` (opens in browser at `http://localhost:8501`).

| Page | Implemented Capabilities and ML Pipeline Integration |
|---|---|
| Overview | Summarizes chronological windows, 14 day origin policy rules, and frozen headline test metrics across all 11 models. |
| Forecast & stock explorer | Interactive filtering by store, department, product, and model; plots demand, safety stock levels, and historical cutoffs. |
| Live inference | Loads saved `.joblib` checkpoints via `rsp.models.load_model`, computes all 38 features dynamically at `o = t - 14`, enforces date cutoff validation, and outputs live `ŷ` and `q`. |
| Model comparison | Tabs for validation selection tuning logs, frozen test metrics, PCA component sweeps, and supporting hierarchical WRMSSE. |
| Model analyses | Interactive tabs displaying Activity A feature ablation heatmaps, Activity C scaling/complexity metrics, and Activity E error tables/charts. |
| Data & EDA | Development window KPIs, exploratory plots, and raw plus engineered column availability audit tables. |
| Export | Filters stored test window backtests or 14 day future forecasts by model and store with direct CSV download. |

Automated integration tests verify that live UI inference matches saved batch predictions and that all seven dashboard pages render without errors. Screenshots from the running application:

![Overview page: chronological split summary and headline test results across all models.](screenshots/ui_0_overview.png)

*Overview page: chronological split summary and headline test results across all models.*

![Forecast and stock explorer: interactive series plot, origin cutoffs, and safety stock comparison.](screenshots/ui_1_explorer.png)

*Forecast and stock explorer: interactive series plot, origin cutoffs, and safety stock comparison.*

![Live inference page: dynamic feature generation at origin t - 14 using loaded model checkpoints.](screenshots/ui_2_live_inference.png)

*Live inference page: dynamic feature generation at origin t - 14 using loaded model checkpoints.*

![Model benchmarking page: validation tuning selection, final test results, PCA sweep, and WRMSSE tabs.](screenshots/ui_3_model_comparison.png)

*Model benchmarking page: validation tuning selection, final test results, PCA sweep, and WRMSSE tabs.*

![Additional analyses page: interactive tabs for feature ablation, computational efficiency, and error profiling.](screenshots/ui_4_analyses.png)

*Additional analyses page: interactive tabs for feature ablation, computational efficiency, and error profiling.*

![Data and EDA page: development data charts and column availability audit tables.](screenshots/ui_5_data_eda.png)

*Data and EDA page: development data charts and column availability audit tables.*

![Export page: filtering and CSV download for test backtest and future 14 day predictions.](screenshots/ui_6_export.png)

*Export page: filtering and CSV download for test backtest and future 14 day predictions.*


# 10. Limitations and methodology notes

1. **NSC cost parameterization:** NSC uses `c_u = 2` per unit short and `c_o = 1` per unit left over, normalized by total demand (`§7`). A sensitivity sweep across multiple cost ratios is reported alongside the main setting.
2. **Conservative final refit cutoff:** Final models fit only on development targets `<= T - 14` rather than through `T - 1`, preserving strict origin isolation for early test days.
3. **Training subsample vs scaling:** All primary models fit on a seeded 300,000 row sample, while evaluation scores all 5.83M validation rows and 5.91M test rows without subsampling. In the scaling study (`§8.2`) up to 3,000,000 rows, Decision Tree gained only 0.82 pp while LightGBM +2.21 pp, XGBoost +1.34 pp slightly degraded under fixed validation hyperparameters, confirming that 300k rows provides a practical balance on CPU hardware.
4. **Price availability:** Sell prices are weekly transaction averages, so features rely exclusively on completed weeks prior to the forecast origin rather than assuming future planned prices.
5. **Under forecast bias:** Tweedie boosted trees achieve the lowest item level WAPE (`71.03%`) but carry `-22.94%` volume bias, increasing unbuffered stock cost and WRMSSE (`1.416`) relative to near unbiased tree ensembles (`Random Forest` WAPE `76.82%`, bias `-1.29%`, WRMSSE `0.833`). Safety stock buffering (`k = 0.4`) recovers most of this penalty under asymmetric costs (`NSC = 1.1299`).
6. **Single seed evaluation:** Experiments ran with fixed seed 42 without multi seed confidence bounds.

# 11. Conclusion

Across 30,461 eligible M5 item store series evaluated over a strict 14 day horizon backtest (`5,909,434` rows), **LightGBM** with Tweedie loss achieves the lowest forecast error (`71.03%` test WAPE, improving by `6.5` percentage points over the 28 day moving average baseline at `77.53%`), the fastest tree training runtime among top models (`50.5 s`), and strong validation to test rank stability (`Spearman rho = 0.99`). Dimensionality reduction via PCA slightly hurts tree accuracy (`71.31%` WAPE) and offers no benefit on linear Ridge models when all components are kept (`80.05%` vs `80.04%`). Finally, pairing point forecasts with a validation selected safety stock buffer (`q = max(0, yhat + k * rstd_28)`) cuts Normalized Stocking Cost from `1.1801` to `1.1299` while increasing demand fill rate from `53.02%` to `66.79%`.

# Appendix: Reproducibility

GitHub Repository: [https://github.com/Shiva0025/Retail_Stock_Planning](https://github.com/Shiva0025/Retail_Stock_Planning); Pretrained Artifacts Folder: [Google Drive](https://drive.google.com/drive/folders/1Q0lyBo_yADIjGhJqh9_NL-J21Fpuumkc?usp=sharing); Dataset Source: [Kaggle M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). Configuration: `configs/full.yaml`; random seed: 42; dataset SHA-256 checksums: `results/full/data_validation.json`; frozen parameters and policies: `results/full/frozen_spec.json` (frozen at 2026-11-27 02:49:10); execution log: `results/full/run_metadata.json`; locked environment dependencies: `requirements-lock.txt`; dashboard entry point: `streamlit run app/streamlit_app.py`.
