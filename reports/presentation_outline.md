# Presentation outline (≈ 12–15 min + live demo)

All numbers are in `reports/final_report.md` (§ given per slide). Use them as shown there; do not round them differently on slides.

| # | Slide | Content | Source |
|---|---|---|---|
| 1 | Title | "How many should we stock?" — M5 daily, 30,490 series | — |
| 2 | Problem | ŷ (forecast) vs q (stock decision); decision at the end of t−14; WAPE + stocking cost | report §1 |
| 3 | Data | 3,049 items × 10 stores, 1,941 days; **missing ≠ zero** (not-yet-listed vs zero sales) | §2, `eda_missing_vs_zero.png` |
| 4 | EDA highlights | weekend peak, Christmas closures, SNAP uplift by state, ~60% zero days, intermittency | §2 figures |
| 5 | Split | D = 1941 → n_test = 194 → test 2015-11-11…2016-05-22; validation = last 194 dev days; fit cutoffs at −14 days | §4, UI Overview |
| 6 | 14-day rule in features | timeline diagram + worked example FOODS_3_090_CA_3 (9 zero days, then 55 units) | §5, walkthrough §4 |
| 7 | Column audit | static / known-in-advance / outcome-like; why price is treated as outcome-like | §3 |
| 8 | Leakage proof | perturb all sales and prices after the origin → bit-identical prediction (test) | §4 |
| 9 | Models | 2 baselines, DT, RF, 4 boosting (AdaBoost, Gradient Boosting, XGBoost, LightGBM; set specified by the TA), Ridge, PCA pipelines; same rows and grids | §6 |
| 10 | Results | validation and test WAPE bars; val vs test ranking; LightGBM 71.03% test WAPE; **bias trade-off** (LightGBM −22.9%: RF better NSC at q = ŷ, LightGBM best with policy) | §6.1–6.2 |
| 11 | PCA | explained variance, component sweep, "same regressor without PCA" | §6.3 |
| 12 | Stock policy | q = ŷ vs ŷ + kσ; k chosen on validation; cost-ratio sensitivity; **NSC** (official: c_u = 2, c_o = 1) | §7 |
| 13 | Analysis A | ablation heatmap: rolling stats ≫ others; lags redundant | §8A |
| 14 | Analysis C | accuracy vs cost scatter; LightGBM accurate and cheap; sklearn GBR/AdaBoost costly (single-threaded); scaling 25k → 3M rows: more data does not help | §8C |
| 15 | Analysis E | demand-level heatmap, under-prediction on spikes, Christmas, correlated residuals | §8E |
| 16 | UI | screenshots, then live demo | §9 |
| 17 | Limitations | refit interpretation, 300k training sample (backed by scaling), WAPE- vs WRMSSE-optimal models, **run history v1 → v2** (AdaBoost fixed by a wider grid) | §10 |

## Demo sequence (≈ 4 min, reproducible)

Start before the talk (artifacts already exist; nothing trains):
```bash
.venv/bin/streamlit run app/streamlit_app.py
```
1. **Overview** (`?page=0`): split dates, n_test = 194, 5,909,434 evaluated rows, the 29 excluded series, the headline table, the metric definitions.
2. **Forecast & stock explorer** (`?page=1`): store CA_3 → FOODS_3 → FOODS_3_090. Show the stock-out gap, then the backtest ŷ (blue) vs policy q (orange), and the dashed line where future forecasts start. Point at the columns *forecast_origin*, *information cutoff* and *mode*.
3. **Live inference** (`?page=2`): FOODS_3_090_CA_3_evaluation, LightGBM.
   * target 2016-06-05 → "genuine future forecast", no actual;
   * target 2016-01-20 → "historical backtest", actual shown; open "Feature values used";
   * target 2014-01-01 → rejected (inside the training period), which shows the safeguard.
4. **Model comparison** (`?page=3`): validation tab (selection) vs final-test tab (frozen choices only); PCA tab.
5. **Analyses** (`?page=4`): A heatmap → C trade-off → E demand-level heatmap.
6. **Export** (`?page=6`): download CA_1 test predictions as CSV (with target_date, forecast_origin, y_hat, q_baseline, q_policy, y).

Backup if the app cannot start: the screenshots in `reports/screenshots/`.

## Suggested split between the four presenters

This is a suggestion only. It is not a record of who did what.

| Part | Slides |
|---|---|
| Problem, data, EDA, audit | 1–4, 7 |
| Temporal protocol, features, leakage | 5, 6, 8 |
| Models, PCA, results, stock policy | 9–12 |
| Analyses, UI demo, limitations | 13–17 + demo |

Each member should still be able to answer questions on every part (see `PROJECT_WALKTHROUGH.md`, "Likely viva questions").
