# Retail Stock Planning — "How many should we stock?"

For every product × store (a **series**) and every day *t* of the test window, the system outputs:

* **ŷ** — forecast of units sold on day *t* (scored with **WAPE**)
* **q** — units to stock for day *t* (the baseline **q = ŷ** is always reported; a safety-stock policy is reported separately)

using **only information available at the end of day t − 14** (the problem statement's 14-day rule).

Dataset: **M5 daily (1D)**: 30,490 series (3,049 Walmart items × 10 stores in CA/TX/WI), 2011-01-29 → 2016-05-22.
The supplied folder holds the original M5 CSVs, from which the fev `m5_1D` configuration is derived. We build the daily
item-store-date data from these CSVs ourselves (see `IMPLEMENTATION_PLAN.md §1`).

| Document | Purpose |
|---|---|
| `REQUIREMENTS_CHECKLIST.md` | every requirement → implementation → evidence → status |
| `IMPLEMENTATION_PLAN.md` | pipeline design, protocol, diagram (written before coding) |
| `PROJECT_WALKTHROUGH.md` | explanation for all team members + likely viva questions |
| `reports/final_report.md` / `.pdf` | final report with actual results and UI screenshots |
| `reports/presentation_outline.md` | slide outline and live demo sequence |
| `kaggle/README.md` | optional Kaggle M5 submission (supporting check only) |

## Results (full run, test window used for final numbers only)

Metrics: **WAPE** = Σ|y − ŷ| / Σy (primary). **NSC** = (c_u·Σmax(y − q, 0) + c_o·Σmax(q − y, 0)) / Σy with c_u = 2, c_o = 1
(official decision metric). Lower is better for both.

| Model | Validation WAPE | **Test WAPE** | NSC (q = ŷ) | NSC (q = ŷ + kσ) |
|---|---|---|---|---|
| **LightGBM** (selected on validation) | 73.32% | **73.04%** | 1.141 | **1.124** |
| PCA + LightGBM | 74.18% | 73.19% | 1.163 | 1.132 |
| XGBoost | 74.72% | 73.91% | 1.158 | 1.135 |
| Random Forest | 77.16% | 76.91% | 1.159 | 1.147 |
| Gradient Boosting | 78.17% | 77.42% | 1.177 | 1.160 |
| Moving average (baseline) | 78.40% | 77.53% | 1.172 | 1.166 |
| Decision Tree | 78.94% | 78.19% | 1.185 | 1.169 |
| Ridge / PCA + Ridge | 81.56% / 81.54% | 80.04% / 80.05% | 1.229 | 1.221 |
| Seasonal naive (baseline) | 91.32% | 91.83% | 1.383 | 1.378 |
| AdaBoost | 123.83% | 131.11% | 1.490 | 1.490 |

Source: `results/full/validation/validation_summary.csv`, `results/full/final/test_metrics.csv`; full discussion in
`reports/final_report.pdf`. Supporting metric (allowed by the TA): WRMSSE (report §6.4). Kaggle M5 check: private **0.69985**,
public 0.89904 (`kaggle/`).

**Reproducibility check.** On 2026-11-19 the whole pipeline (all 12 stages) was re-run from scratch with unchanged settings.
Every validation and test metric was **identical** to the earlier run, to at least five decimals, and the regenerated Kaggle file was
byte-for-byte identical in its forecasts. Earlier outputs are kept locally in `archive/` (not pushed).

## Pipeline

```
validate data → calendar & split (D=1941, n_test=194) → EDA (dev only) → column audit
→ leakage-safe features at origin t−14 → chronological tuning on validation
→ benchmark (DT, RF, 4 boosting: AdaBoost/GBR/XGBoost/LightGBM, PCA pipelines, baselines) → stock-policy selection
→ analyses A (ablation) · C (efficiency) · E (errors) → FREEZE → final test run (latest 10%)
→ saved models/predictions/report → Streamlit UI (reads artifacts, never trains)
```

| Window | Dates | Use |
|---|---|---|
| Training for validation models | targets 2011-01-29 → 2015-04-17 (sampled 300k rows from the last 730 days) | fit |
| Validation | 2015-05-01 → 2015-11-10 (194 days) | tuning, policy k, analyses |
| Final refit | targets ≤ 2015-10-28 (= test start − 14) | frozen final models |
| **Test** | **2015-11-11 → 2016-05-22, n_test = round(0.10 × 1941) = 194** | used once |
| Future | 2016-05-23 → 2016-06-05 | genuine forecasts (no actuals) |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # exact versions used: requirements-lock.txt
.venv/bin/pip install -e .
```
Put the M5 CSVs (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) in `Dataset/`.

Tested with Python 3.14 (plus `playwright` for screenshots only), scikit-learn 1.9.1, LightGBM 4.7, XGBoost 3.4 on a 12-thread
i5-12450H with 14 GB RAM; no GPU is used.

## Running

Each stage is a separate command and saves its outputs; stages resume from saved results.
`scripts/run_capped.sh` runs stages **one at a time under a hard memory cap** (systemd `MemoryMax`, default 5G),
so the pipeline (not your desktop) is stopped if RAM runs short. Do not run two heavy stages in parallel on a 14 GB machine.

**Smoke test** (300 seeded series, tiny models, ~1.5 min, < 1 GB RAM; results are NOT project results):
```bash
scripts/run_capped.sh configs/smoke.yaml prepare eda tune ablation efficiency_scaling freeze final future efficiency errors wrmsse report
```

**Full run** (all 30,490 series; ≈ 2–3 h on the machine above; peak ≈ 3–4 GB):
```bash
scripts/run_capped.sh configs/full.yaml prepare eda tune ablation efficiency_scaling freeze final future efficiency errors wrmsse report
```
Without systemd: `.venv/bin/python -m rsp.cli <stage> --config configs/full.yaml`.
Threads: `RSP_N_JOBS` (default = logical cores − 4). Memory cap: `RSP_MEM_MAX`.

| Stage | What it does | Main outputs |
|---|---|---|
| `prepare` | validate CSVs, build arrays, split | `artifacts/full/data/`, `results/full/data_validation.json` |
| `eda` | development-only EDA | `reports/figures/eda_*.png`, `results/full/eda/` |
| `tune` | grid per model, chronological validation | `results/full/validation/{tuning_log,validation_summary}.csv` |
| `ablation` | analysis A | `results/full/analysis/ablation/` |
| `efficiency_scaling` | analysis C (training-size scaling) | `results/full/analysis/efficiency/scaling_results.csv` |
| `freeze` | choose policy k per model, preferred model, write the frozen spec | `results/full/frozen_spec.json` |
| `final` | refit at T−14, **single** test evaluation, future forecasts | `results/full/final/`, `artifacts/full/{models,predictions}/` |
| `future` | genuine 14-day forecasts after the last data date | `artifacts/full/predictions/future/` |
| `efficiency` | analysis C (inference time, size, complexity) | `results/full/analysis/efficiency/efficiency_table.csv` |
| `errors` | analysis E (validation + descriptive test) | `results/full/analysis/errors/` |
| `wrmsse` | supporting metric WRMSSE (official M5 metric), all models | `results/full/analysis/wrmsse/` |
| `report` | report figures and tables | `reports/figures/`, `reports/tables/` |

`final` refuses to run without a frozen spec, and refuses to run again once test results exist (unless you pass `--force`, which is for exact reproduction only).

**Tests** (synthetic data + smoke artifacts; ~30 s):
```bash
.venv/bin/python -m pytest -q
```
They cover the leakage test (changing all sales and prices after the origin leaves features and predictions unchanged),
calendar-day lags, rolling windows ending at the origin, completed-week prices, training cutoffs, split boundaries,
WAPE / zero-denominator behaviour, q = ŷ equality, complete eligible coverage, model save/load, the equality of UI
inference and saved backtests, and every UI page.

**Report, screenshots, PDF** (after the full run):
```bash
.venv/bin/python scripts/ui_screenshots.py configs/full.yaml          # real screenshots of every UI page (uses installed Google Chrome via Playwright)
.venv/bin/python scripts/build_report.py configs/full.yaml            # reports/final_report.md (+ results section of the walkthrough)
cd reports && pandoc final_report.md -o final_report.pdf --pdf-engine=xelatex -V mainfont="DejaVu Sans" \
  -V monofont="DejaVu Sans Mono" -V geometry:margin=1.8cm -V documentclass=extarticle -V fontsize=9pt --toc
```

**Kaggle submission** (optional supporting check; see `kaggle/README.md`):
```bash
systemd-run --user --scope -p MemoryMax=5G .venv/bin/python kaggle/make_submission.py   # -> kaggle/submission.csv (not committed, 13 MB)
```

**UI**
```bash
.venv/bin/streamlit run app/streamlit_app.py                               # full-run artifacts
RSP_CONFIG=configs/smoke.yaml .venv/bin/streamlit run app/streamlit_app.py  # smoke artifacts
```

## Outputs

* Predictions: `artifacts/full/predictions/test/<model>.parquet` with `series_id, item_id, store_id, dept_id, cat_id,
  state_id, target_date, forecast_origin, model, y_hat, q_baseline, q_policy, y` (actual only in test outputs);
  `.../future/<model>.parquet` (no `y`, labelled genuine future forecast).
* Models: `artifacts/full/models/final/<model>.joblib`.
* Metadata: `results/full/run_metadata.json` (stage status, hardware, versions), `results/full/frozen_spec.json`
  (hyperparameters, features, policy, seeds, split, data SHA-256).

## Reproducibility

Seed 42 everywhere (row sampling, models, PCA); data files identified by SHA-256 in `data_validation.json`;
the hyperparameter grids are declared in `configs/full.yaml` before running; exact package versions are in `requirements-lock.txt`.
Multi-threaded tree libraries may differ in the last digits between machines.

## Project layout

```
src/rsp/            data.py (validation, split) · features.py (leakage-safe, origin t−14) · models.py · pipeline.py (tune/freeze/final)
                    metrics.py (WAPE, NSC, WRMSSE) · policy.py (q = ŷ, q = ŷ + kσ) · forecast.py (UI inference) · eda.py · audit.py
src/rsp/analysis/   ablation.py (A) · efficiency.py (C) · errors.py (E) · wrmsse_eval.py
app/                streamlit_app.py (7 pages)
configs/            full.yaml · smoke.yaml
scripts/            run_capped.sh · build_report.py · ui_screenshots.py · apply_ta_update.py
tests/              30 tests (leakage, lags, split, metrics, coverage, model I/O, UI)
kaggle/             make_submission.py · README.md · local_score.json
results/full/       metrics, tables, frozen_spec.json, run_metadata.json (small; committed)
reports/            final_report.md/.pdf · figures/ · tables/ · screenshots/ · presentation_outline.md
not in git:         Dataset/ (M5 CSVs) · artifacts/ (models, predictions, ~3 GB) · archive/ · logs/ · .venv/
```

## Known limitations and clarifications

1. **NSC** uses the official course definition: NSC = (c_u·Σmax(y−q,0) + c_o·Σmax(q−y,0)) / Σy with c_u = 2, c_o = 1.
   We also report a sensitivity table over other cost ratios, as a check only.
2. **Boosting set** as specified by the TA: AdaBoost, Gradient Boosting, XGBoost, LightGBM. HistGradientBoosting and CatBoost were run
   in an earlier version and removed on that instruction (`scripts/apply_ta_update.py`; outputs archived). The selected model is unchanged.
3. **Refit vs. cutoff.** The statement allows refitting on all development data but also forbids information after t−14. We use the
   conservative reading: final models are fitted on development targets ≤ T−14. Lag inputs are refreshed with actual sales as they become ≥ 14 days old.
4. Models are trained on a seeded 300k-row sample (sklearn DT/RF/AdaBoost/GBR cannot fit ~40M rows on this machine). Evaluation is never subsampled.
5. Prices: we use the last *completed* price week at the origin (M5 prices are weekly averages); planned future prices are not assumed.
