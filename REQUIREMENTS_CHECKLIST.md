# Requirements Checklist

Status legend: ✅ done & verified · ⚠️ done, but pending an official clarification · ❌ failed / not done

Evidence paths are relative to the project root. "Report §" refers to `reports/final_report.md` / `.pdf`.
All results come from the **full run** (`configs/full.yaml`, all 30,490 series), not the smoke test.

## A. Official requirements — problem statement (PS)

| # | Requirement | Implementation | Evidence | Status |
|---|---|---|---|---|
| R1 | ŷ for every series × test day | 13 predictors scored on every eligible test row | `artifacts/full/predictions/test/*.parquet` (5,909,434 rows each); `tests/test_pipeline_artifacts.py::test_complete_eligible_test_coverage` | ✅ |
| R2 | Stock decision q; always also report q = ŷ | `q_baseline = y_hat` (exact; asserted in `final`); separate `q_policy = max(0, ŷ + k·σ28)` | `src/rsp/policy.py`; `test_q_baseline_is_exactly_yhat`; prediction files have `q_baseline`, `q_policy` | ✅ |
| R3 | Daily (1D) data only | M5 daily; local CSVs = source of fev `m5_1D` (format deviation documented) | `IMPLEMENTATION_PLAN.md §1`; Report §2 | ✅ |
| R4 | n_test = round(0.10·D), last days; report test start and n_test | D = 1941 → n_test = 194; test 2015-11-11 → 2016-05-22 | `artifacts/full/data/split.json`; `test_split_boundaries`; Report §4 | ✅ |
| R5 | Development split train/validation by time only | validation = last 194 dev days (2015-05-01 → 2015-11-10); no random splits | `split.json`; Report §4 | ✅ |
| R6 | Evaluate all valid test rows of series with ≥ 1 valid dev obs; report exclusions | 30,461 series / 5,909,434 rows; 29 excluded (launch inside test), listed with reason | `results/full/final/coverage.json`; `split.json` → `excluded_test_series` | ✅ |
| R7 | Test used once; no tuning/encoding/scaling/imputation on test | all choices frozen on validation (`frozen_spec.json`) before `final`; `final` refuses to run twice; imputation is a fixed rule; scalers/PCA fitted on training rows inside pipelines | `src/rsp/pipeline.py::final`; `results/full/run_metadata.json` | ✅ |
| R8 | 14-day rule | features read only positions ≤ t−14; training targets ≤ window start − 14; leakage test perturbs everything after the origin → identical prediction | `src/rsp/features.py`; `tests/test_features_leakage.py` (12 tests) | ✅ |
| R9 | Column audit table | every raw column + engineered features: type, availability, transformation, justification | `reports/tables/column_audit.md`; Report §3; UI "Data & EDA" | ✅ |
| R10 | WAPE primary metric | pooled Σ\|y−ŷ\|/Σ\|y\|, percentage display, NaN on zero denominator | `src/rsp/metrics.py`; `tests/test_metrics_policy.py` | ✅ |
| R11 | NSC decision metric | **official definition supplied by course staff (§7.2):** NSC = (c_u·Σmax(y−q,0) + c_o·Σmax(q−y,0)) / Σy, c_u = 2, c_o = 1 — identical to the implemented formula; plus a cost-ratio sensitivity check | `rsp.metrics.nsc`; `test_cost_equals_wape_when_symmetric`; Report §7 | ✅ |
| R12 | Additional metrics of our choice (TA) | **WRMSSE** (official M5 metric) on the project protocol for all models + Kaggle submission: public 0.89904, **private 0.69985** (winner 0.52043); local implementation matches Kaggle's public score | `rsp.metrics.wrmsse` (+2 tests); `results/full/analysis/wrmsse/`; `kaggle/`; Report §6.4 | ✅ |

## B. Marking scheme

| Component | Marks | Implementation | Evidence | Status |
|---|---|---|---|---|
| EDA & preprocessing | 2 | development-only EDA (8 figures, tables), schema validation, missing-vs-zero, intermittency, events/SNAP, column audit, leakage-safe features | Report §2–3, §5; `reports/figures/eda_*.png`; `results/full/eda/` | ✅ |
| PCA | 1 | log1p → StandardScaler → PCA fitted in-pipeline on training rows; k swept on validation; PCA+Ridge vs Ridge and PCA+LightGBM vs LightGBM; explained variance and loadings | Report §6.3; `pca_analysis.png`; `results/full/validation/pca_*.csv` | ✅ |
| Random Forest | 1 | `RandomForestRegressor`, 4-config grid | Report §6; test WAPE 76.91% | ✅ |
| Boosting ("all prescribed types") | 2 | **set specified by the TA:** AdaBoost, Gradient Boosting, XGBoost, LightGBM (HistGB and CatBoost removed on instruction; outputs archived; selection unchanged) | Report §6; `scripts/apply_ta_update.py`; `frozen_spec.json` → `amendments` | ✅ |
| Decision Tree | 1 | `DecisionTreeRegressor`, 4-config grid | Report §6; test WAPE 78.19% | ✅ |
| Model comparison with appropriate metrics | (in above) | same rows and grids; WAPE + MAE/RMSE/bias + NSC + fill rate + WRMSSE; validation and test tables; val-vs-test consistency | Report §6.1–6.2 | ✅ |
| Analysis A — feature ablation | 2 | 8 groups removed one at a time + lags/rolling-only, all 11 ML models (110 runs), importance by group, PCA sweep | Report §8A; `results/full/analysis/ablation/` | ✅ |
| Analysis C — efficiency | 2 | tuning vs final fit time, inference time (5 repeats, median), size, complexity, training-size scaling, hardware/threads | Report §8C; `results/full/analysis/efficiency/` | ✅ |
| Analysis E — error analysis | 2 | over/under split, demand-level (dev-defined), day class (zero/spike), store/category/dept/dow/events/history, daily WAPE, residual correlation, hardest series; validation + descriptive test | Report §8E; `results/full/analysis/errors/` | ✅ |
| Functional UI integrated with the pipeline | 2 | Streamlit, 7 pages; reads saved artifacts, never trains; live inference with frozen models; backtest vs future labels; origin/cutoff/model/policy shown; export; graceful errors | `app/streamlit_app.py`; `reports/screenshots/`; `test_streamlit_app_all_pages`; `test_forecaster_matches_saved_backtest` | ✅ |
| Viva | 5 | (team) walkthrough + viva Q&A + presentation outline | `PROJECT_WALKTHROUGH.md`; `reports/presentation_outline.md` | — team |

## C. Our implementation choices (not official requirements)

| Choice | Why | Where |
|---|---|---|
| Validation window = last 194 dev days | mimics the test length | `split.json` |
| Final fit on dev targets ≤ T−14 (conservative reading of "refit") | reconciles refit permission with the t−14 cutoff | Report §4 |
| Fixed model per window; lag inputs refreshed up to t−14 | realistic rolling-origin use without refitting | Report §4 |
| 300k seeded training sample from the last 730 days | sklearn DT/RF/AdaBoost/GBR cannot fit ~40M rows on 14 GB RAM; same sample for every model | `configs/full.yaml` |
| Missing = before first price week | price records prove listing; no sales outside listed weeks | `data_validation.json` |
| Price from the last completed week | `sell_price` is a weekly average, not documented as planned | Report §3 |
| Deterministic short-history fallback | keeps every eligible series; no fitted imputer | `features.py::apply_fallback` |
| Forecast clipping at 0 for all models | sales are non-negative | `models.py::predict` |
| Safety-stock policy q = ŷ + k·σ28, k on validation | newsvendor logic under c_u > c_o | `policy.py` |

## D. Engineering requirements from the brief

| Item | Evidence | Status |
|---|---|---|
| Smoke and full configurations | `configs/smoke.yaml`, `configs/full.yaml`; the smoke run of all 11 stages re-verified after the last code change | ✅ |
| Resource-safe execution | `scripts/run_capped.sh` (systemd MemoryMax); peak RAM per stage recorded in `logs/` | ✅ |
| Tests (28, all passing) | keys/alignment, calendar lags, split boundaries, cutoffs, metrics and zero denominator, q=ŷ, coverage, save/load, UI, leakage | ✅ |
| Saved predictions with ids, target_date, forecast_origin, model, y_hat, q_baseline, q_policy, y (test only) | `artifacts/full/predictions/{test,future}/` | ✅ |
| Experiment metadata (config, seeds, data SHA-256, split, stage status) | `results/full/frozen_spec.json`, `run_metadata.json`, `data_validation.json` | ✅ |
| README, walkthrough, report (MD + PDF), presentation outline | root + `reports/` | ✅ |
| .gitignore for data, archives, artifacts | `.gitignore` | ✅ |

## E. Execution record (honest notes)

* The first full tuning attempt was OOM-killed, together with desktop applications, because two heavy jobs ran at the same time.
  After that, stages ran sequentially under a 5 GB cap. Tuning resumed from saved per-configuration results.
* The `final` stage's **single test evaluation completed and was saved**. The process was then stopped by the 5 GB cap while building the
  future forecasts. The test evaluation was **not** re-run. Future forecasts were produced by a separate `future` stage.
* A bug introduced by the later memory fix (a variable used after deletion, at the end of `final`) was found during the smoke
  re-verification and fixed. The full-run test results were produced before that edit and are unaffected.
* After the course staff's clarifications, `scripts/apply_ta_update.py` relabelled NSC (no value changed), removed HistGB and CatBoost
  (archived), and added an amendment to `frozen_spec.json`. Analyses and reports were regenerated from saved outputs. No model was
  refitted and the test window was not re-evaluated.
* **Full retrain from scratch (2026-11-19, final model set):** all 12 stages re-run with unchanged settings; every validation and
  test metric was identical to the earlier run and all stages stayed under the 5 GB cap. Earlier outputs are archived locally
  (`archive/`, not in git). The test window was scored again only as this exact reproduction; no choice changed.
* Smoke-test results are never reported as project results.

## F. Clarifications (all resolved)

1. **NSC**: official definition supplied by the course staff; it equals the implemented formula (values unchanged, label only).
2. **Boosting set**: the TA specified AdaBoost, Gradient Boosting, XGBoost and LightGBM.
3. **Additional metrics**: the TA allowed metrics of our choice; WRMSSE added (§6.4).
4. **Refit interpretation**: our conservative reading (final fit on development targets ≤ T−14) is documented. Not raised with the TA.
