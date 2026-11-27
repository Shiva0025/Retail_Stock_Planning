# Project Walkthrough — for every team member

This document explains the project end to end, so that any one of us can defend any part of it in the viva.
Numbers quoted in §9 come from the saved result files of the full run (paths given); nothing is typed in by hand.

---

## 1. The problem in plain words

A retailer must decide, for every product in every store, how many units to have on the shelf each day.
Too few → lost sales; too many → wasted money/space. We must make this decision **14 days in advance**:
the decision for day *t* is made at the **end of day t − 14** (the *forecast origin*).

Two different outputs per (series, day):

| | What it is | Example |
|---|---|---|
| **ŷ (y_hat)** | a *forecast*: our best guess of units that will sell on day t | "we expect 3.4 units" |
| **q** | a *decision*: how many units to stock | "stock 4.6 units" |

The official baseline is **q = ŷ** ("stock what you expect to sell"). We always report it. We also report a
safety-stock policy **q = max(0, ŷ + k·σ)**, because running out usually costs more than one extra unit on the shelf.

## 2. The data

* **Series** = one item in one store, e.g. `FOODS_3_090_CA_3` = item FOODS_3_090 in store CA_3. There are 30,490 series.
* **Observation** = units sold by one series on one date. 1,941 dates (2011-01-29 → 2016-05-22).
* `calendar.csv` = per-date info: weekday, holidays/events, SNAP days (US food-stamp days, per state). It runs 28 days
  *past* the sales data, which lets us make genuine future forecasts.
* `sell_prices.csv` = weekly average price per item, store and week.

**Missing ≠ zero.** In the raw file, an item that was not yet sold in a store shows 0 for every early day. We
found that *every* unit ever sold falls in a week that has a price record, and that price records have no gaps after an
item's first one. So days before an item's first price week mean "**not yet listed**" (missing: 12.3M cells), while
zeros after that are **real zero sales** (≈59.6% of valid days). We keep missing as NaN; we never fill a missing target with 0.

Code: `src/rsp/data.py` (`prepare`), checks saved to `results/full/data_validation.json`.

## 3. The split (official rules + our choices)

* D = 1,941 days → **n_test = round(0.10 × 1941) = round(194.1) = 194** → test = **2015-11-11 … 2016-05-22**.
* Development data = everything before. We split it **by time**: validation = the last 194 development days
  (2015-05-01 … 2015-11-10), training = before that.
* A model that predicts the validation window may only learn from targets ≤ **2015-04-17** (validation start − 14).
  Final models may only learn from targets ≤ **2015-10-28** (test start − 14). Why? The first test prediction is made at the end
  of 2015-10-28. A model trained on later sales would contain information the retailer did not have at that moment.
* **Eligible rows** (official): all listed test-window days of series with ≥ 1 listed day before the test start.
  29 series are excluded (they launch inside the test window). The list and reason are in `artifacts/full/data/split.json`.

Code: `make_split` in `src/rsp/data.py`.

## 4. One training example, and the 14-day rule in features

One supervised example = **(series, target day t)** → features computed at origin **o = t − 14**, label **y_t**.

### Worked example (real numbers: `reports/tables/worked_example.json`)
Series `FOODS_3_090_CA_3`, target **t = 2016-01-20** → origin **o = 2016-01-06**.

* Allowed: sales up to 2016-01-06; the calendar of 2016-01-20 (a Wednesday, no event); the catalogue (store CA_3, FOODS, …);
  the price of the last *completed* price week by 2016-01-06.
* Forbidden: sales on 2016-01-07 … 2016-01-20.

| feature | how it is computed |
|---|---|
| `lag_14` | y on 2016-01-06 (the same weekday as t, two weeks back) |
| `lag_21`, `lag_28`, `lag_35`, `lag_42` | y on 2015-12-30, 12-23, 12-16, 12-09 |
| `lag_364` | y on 2015-01-21 (the same weekday one year back) |
| `rmean_7` | mean of y over 2015-12-31 … 2016-01-06 |
| `rmean_28/56/182`, `rstd_28`, `rmax_28`, `zero_frac_28` | windows that **end at** 2016-01-06 |
| `dow_mean_4` | mean of lag_14, lag_21, lag_28, lag_35 |
| `exp_mean`, `hist_len`, `days_since_sale` | all listed history up to 2016-01-06 |
| `item_rmean_28`, `store_dept_rmean_28` | the same 28-day mean, averaged over the item's 10 stores / the store's department |
| `price_origin` | the price of the week 2015-12-26 … 2016-01-01 (the last week finished by 2016-01-06) |
| `dow, dom, month, weekofyear, ev_*, snap, is_christmas` | properties of **2016-01-20** (calendars are published in advance) |

**The actual numbers for this example** (`reports/tables/worked_example.json`) are a lesson in themselves.
This item is normally a top seller (lag_364 = 105 units a year earlier), but it sold **0 units on every day from 2015-12-31 to
2016-01-06** (days_since_sale = 9 at the origin, rmean_28 = 1.64, lag_14 = lag_21 = 0). On the target day it sold **55**.
This is almost certainly a stock-out recorded as zero sales, followed by a restock. Nothing available at the origin can reveal
the restock date, so any honest 14-day-ahead forecast under-predicts here. The frozen LightGBM model forecasts **ŷ = 7.32**
(policy stock q = 8.07) for this day, versus 55 actually sold. You can reproduce this live in the UI (Live inference page). Errors like this appear in the error analysis as the
"hardest series" (this exact series tops that list).

**Lags are in calendar days, not row positions.** The data is stored as one column per calendar day, with missing days kept as NaN,
so "column t − 14" always means 14 calendar days earlier.

**Rolling windows cannot leak.** We use cumulative sums: `sum(days a..o) = cs[o+1] − cs[a]`. Only positions ≤ o are read, so
"shift before rolling" is built into the arithmetic.

**Short histories.** If a window falls before the item's launch, the value is NaN. A fixed rule (not learned from data) fills it with the series'
mean up to the origin, or 0 if there is no history at all, and `hist_len` tells the model how much history exists. No eligible series is dropped.
Counts of rows needing this fallback: `results/full/features/fallback_*.json`.

**Proof by test.** `tests/test_features_leakage.py::test_leakage_features_and_prediction_unchanged` replaces every sale
*and price* after the origin with random values and checks that the features **and a fitted model's prediction** stay bit-identical.
A companion test checks that changing the origin day itself *does* change the features, so the first test can actually catch a leak.

Code: `src/rsp/features.py`.

## 5. Column audit (required by the statement)

`reports/tables/column_audit.md` lists every raw column: meaning, type (static / known-in-advance / outcome-like), availability for day t, transformation and justification.
Key judgement calls:
* **Sales** are outcome-like → used only when lagged ≥ 14 days.
* **Calendar, events, SNAP** are known in advance → used for day t itself.
* **Price** is the ambiguous column. The statement allows *planned* prices, but M5's `sell_price` is a weekly **average**
  (it depends on sales during that week), and nothing documents it as planned. We therefore treat it as outcome-like and use only the last
  **completed** week at the origin.
* `item_id` is not a raw feature. 3,049 arbitrary codes would mean nothing to a tree; the series' own history already identifies it.
* `year` is not used. Trees cannot extrapolate to an unseen year; recent lags carry the trend.

## 6. Models

All models get the **same feature matrix**, the **same 300k sampled training rows**, the **same validation rows** and a small
grid of **~4 configurations** declared in `configs/full.yaml` before running. Seed 42. Forecasts are clipped at 0 for every model.

| Model | Idea (one line) | Library |
|---|---|---|
| Seasonal naive | ŷ_t = y_{t−14} (same weekday) | — |
| Moving average | ŷ_t = mean of the 28 days ending t−14 | — |
| Decision Tree | one tree of if/else splits; leaves predict mean demand | sklearn |
| Random Forest | average of 150 deep trees on bootstrap samples and random feature subsets (reduces variance) | sklearn |
| AdaBoost (R2) | trees fitted in sequence on re-weighted samples; badly predicted rows get more weight | sklearn |
| Gradient Boosting | each new tree fits the residuals (negative gradient) of the current ensemble | sklearn |
| XGBoost | regularised gradient boosting, second-order gradients | xgboost |
| LightGBM | leaf-wise histogram boosting; Tweedie loss option for zero-heavy counts | lightgbm |
| Ridge | linear regression with an L2 penalty; one-hot calendar/catalogue; log1p + standardised numeric features | sklearn |
| **PCA + Ridge**, **PCA + LightGBM** | numeric block → log1p → standardise → PCA(k), then the regressor | sklearn |

**Which boosting algorithms?** The marking scheme says "all prescribed types"; the TA specified **AdaBoost, Gradient Boosting,
XGBoost and LightGBM**. (We had also run HistGradientBoosting and CatBoost; they were removed on the TA's instruction. LightGBM was
the validation winner either way. We then re-ran the whole pipeline from scratch with the final model set, and every number came
out identical, so the results are reproducible.)

**PCA explained.** PCA rotates the 23 correlated numeric features (lags and rolling means are strongly correlated) into
uncorrelated components ordered by variance, and keeps the first k. It is *not* a regressor, so we benchmark it as
"PCA + regressor" and compare it with **the same regressor without PCA** (same rows, same hyperparameters). Scaler and PCA are fitted inside
the pipeline on training rows only. Categorical codes are not put through PCA. Variance of 0/1 indicators of unordered categories is not
meaningful to rotate, so they are one-hot encoded (Ridge) or passed through (LightGBM) next to the components.
k is chosen on validation from {3, 5, 8, 12, 16, 20, all}. Explained variance: `results/full/validation/pca_explained_variance.csv`.

## 7. Metrics

* **WAPE = Σ|y − ŷ| / Σ|y|**, pooled over *all* evaluated rows (not an average of per-series WAPEs, which would be dominated by tiny series).
  Shown as a percentage. If Σ|y| = 0 the function returns NaN; no epsilon is added.
* Supporting: MAE, RMSE, bias = Σ(ŷ − y)/Σy.
* **NSC (Normalised Stocking Cost, official course definition):** NSC = (c_u·Σmax(y−q,0) + c_o·Σmax(q−y,0)) / Σy, with
  c_u = 2 and c_o = 1. With c_u = c_o = 1 and q = ŷ it equals WAPE. A sensitivity table shows c_u/c_o ∈ {0.5, 1, 2, 4, 9}.

## 8. From forecast to stock decision

`q_policy = max(0, ŷ + k·σ28)`. Here σ28 is the series' standard deviation over the 28 days ending at the origin (known when deciding).
k is chosen from a grid **on validation** for each model, then frozen. Newsvendor logic: when a shortage costs c_u and excess costs c_o,
the best stock level is the c_u/(c_u+c_o) quantile of demand, which for c_u = 2c_o is above the mean.
So the policy adds a demand-scaled safety margin. Code: `src/rsp/policy.py`.

## 9. Results

See §11 at the end of this file (generated from the result files by `scripts/build_report.py`).

## 10. Training vs. inference, and what the UI does

* Training (`python -m rsp.cli tune|final`): build features → fit → save `artifacts/full/models/final/*.joblib`.
* Inference: (a) batch, during the `final` stage for every eligible test row, then saved as parquet; (b) on demand in the UI:
  `src/rsp/forecast.py` builds features for one series from the series' item group and store-department group (exactly
  what the hierarchy features need) and runs the saved model. A test confirms it reproduces the saved backtest values.
* The UI never trains. It labels test-window outputs as **historical backtests** and the 14 days after the data end as
  **genuine future forecasts**. It rejects dates inside the training period, because those would be in-sample.

## Likely viva questions (answers specific to this implementation)

1. **Why not a random train/test split?** Rows from the future would train a model that is then scored on the past. In time series,
   that leaks seasonal and trend information. The statement also forbids it.
2. **Why is lag 7 not a feature?** For target t, day t−7 is after the origin t−14, so it is unknown when the decision is made. The smallest lag is 14.
3. **How do you know there is no leakage?** By construction (only positions ≤ origin are read; models are fitted on targets ≤ cutoff) and by test
   (changing everything after the origin leaves predictions bit-identical).
4. **Test sales are used as lag features later in the test window — isn't that leakage?** No. On 2016-03-01 the retailer
   knows sales up to 2016-02-16. Using them as inputs is realistic. They are never used to fit, tune or select anything.
5. **Why sample 300k training rows?** sklearn's DT/RF/AdaBoost/GBR are CPU-only and cannot fit ~40M rows in 14 GB RAM. All models use the same sample,
   so the comparison is fair. Evaluation uses every eligible row. The efficiency analysis shows how accuracy changes with sample size.
6. **Why WAPE instead of MAPE?** MAPE divides by y, which is 0 on ~60% of days. WAPE pools the errors, so it is defined whenever total demand > 0.
7. **Squared-error models vs WAPE?** WAPE is an absolute-error metric (its optimum is the median), while squared loss targets the mean.
   We let the tuning grid try count-aware losses (Poisson/Tweedie) where the library supports them, and pick on validation WAPE.
8. **What does PCA buy you?** Decorrelated inputs for Ridge and fewer dimensions. Our sweep shows how much accuracy each k keeps (see results).
   Tree models do not need decorrelated inputs, so PCA mostly costs them accuracy.
9. **Why did AdaBoost do badly?** AdaBoost.R2 up-weights the rows with the largest relative error. With heavy-tailed counts those are rare spikes, so later
   trees chase outliers, and the weighted-median combination becomes unstable. This is a property of the algorithm on this data, not a bug; we report it as is.
10. **Why is q different from ŷ?** ŷ estimates demand; q is a business decision that also depends on costs. Under-stocking is assumed to cost more, so q ≥ ŷ.
11. **What is WRMSSE and why does it rank models differently from WAPE?** WRMSSE is the official M5 metric. It scales each series'
    RMSE by its naive one-step error and averages over 12 aggregation levels (total, state, store, …, item×store), weighted by dollar sales.
    It therefore rewards forecasts that *add up* correctly. Our Tweedie LightGBM was selected on item-level WAPE. It under-forecasts total sales
    (−28.6% on validation, −22.9% on test), so it is best on WAPE but poor on WRMSSE (test 1.416, worse than the naive baselines), where
    Gradient Boosting (0.816) and Random Forest (0.833) are best. We did not switch models after seeing that, because the selection rule was
    fixed before testing.
12. **How do you know your WRMSSE code is right?** Two unit tests check it (a perfect forecast scores 0; a hand-computed example scores 1).
    As an outside check, it also reproduced the score Kaggle gave our one M5 competition submission (see README).
13. **Which open questions did the course staff resolve?** NSC: the official formula equals what we implemented (c_u = 2, c_o = 1, ÷ Σy). Boosting: the TA specified AdaBoost, Gradient Boosting, XGBoost and LightGBM. The TA also allowed additional metrics of our choice, so we added WRMSSE.
14. **If you run it again, do you get the same numbers?** Yes. We re-ran all 12 stages of v1 from scratch and every validation and test metric
    (e.g. v1 LightGBM test WAPE 73.04%, NSC 1.124) was identical, because the seed (42), data, grids and features are fixed.
15. **Why are there two versions (v1, v2)?** v1's AdaBoost grid fixed learning rate 0.5 and linear loss, and AdaBoost failed (131% test WAPE,
    already 124% on validation). For v2 we declared wider grids for every model before running (`configs/full.yaml`; v1: `configs/full_v1.yaml`),
    then tuned, froze and scored as before. v2 is official: LightGBM test WAPE 71.03%, NSC with policy 1.130, AdaBoost 76.98%. The test window
    has therefore been scored three times (v1, its reproduction, v2); no choice was made on test results. Full comparison: report §10.

## 11. Results (generated from result files — do not edit by hand)

Full run, test window 2015-11-11 → 2016-05-22 (5,909,434 rows, 30,461 series; 29 excluded).

| model | validation WAPE | test WAPE | test bias | NSC q=ŷ | NSC policy | k |
|---|---|---|---|---|---|---|
| LightGBM | 71.82% | 71.03% | -22.94% | 1.1801 | 1.1299 | 0.4 |
| PCA + LightGBM | 71.86% | 71.31% | -28.33% | 1.2113 | 1.1386 | 0.4 |
| XGBoost | 74.20% | 72.45% | -26.81% | 1.2207 | 1.1545 | 0.5 |
| Random Forest | 77.13% | 76.82% | -1.29% | 1.1587 | 1.1463 | 0.2 |
| AdaBoost | 77.52% | 76.98% | -3.13% | 1.1704 | 1.1548 | 0.2 |
| Gradient Boosting | 77.67% | 77.16% | -2.78% | 1.1713 | 1.1546 | 0.2 |
| Moving average (28d to t-14) | 78.40% | 77.53% | -1.81% | 1.1720 | 1.1657 | 0.1 |
| Decision Tree | 78.94% | 78.19% | -2.42% | 1.1850 | 1.1694 | 0.2 |
| Ridge (no PCA) | 81.56% | 80.04% | -5.73% | 1.2293 | 1.2206 | 0.2 |
| PCA + Ridge | 81.54% | 80.05% | -5.73% | 1.2294 | 1.2207 | 0.2 |
| Seasonal naive y[t-14] | 91.32% | 91.83% | -1.13% | 1.3831 | 1.3782 | 0.2 |

* **Selected on validation:** LightGBM. On test it beats the best baseline (Moving average (28d to t-14), 77.53%) by 6.5 pp.
* **PCA:** PC1 explains 54.94%; fewer components → worse WAPE; PCA+Ridge with all components = Ridge (rotation); PCA hurts LightGBM slightly.
* **Ablation:** rolling statistics matter most for every model; calendar second; lags redundant given rolling.
* **Efficiency:** LightGBM fits in 50.5 s; sklearn Gradient Boosting 681 s and AdaBoost 600 s (single-threaded) for worse accuracy; more training data (up to 3,000,000 rows) did not help any model.
* **Errors:** relative error falls with demand level; spikes are ~all under-predicted; residuals of the ML models are highly correlated (they fail on the same rows).
* **Bias trade-off:** LightGBM under-forecasts totals (bias -22.94%); with q = ŷ, Random Forest has the lowest NSC; with the safety-stock policy, LightGBM is lowest. WRMSSE favours the unbiased sklearn trees.
* NSC uses the official course definition (c_u = 2, c_o = 1, divided by Σy).
* Run history: v1 → exact reproduction → v2 (wider pre-declared grids; official). See report §10.

Full tables, figures and interpretation: `reports/final_report.md` / `.pdf`.
