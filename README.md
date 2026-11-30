# Retail Stock Planning

Daily product store demand forecasting (`ŷ`) and inventory stocking quantity (`q`) across 30,490 Walmart M5 series under a strict 14 day forecast origin cutoff (`o = t - 14`).

All predictions, metrics, feature pipelines, and interactive dashboards respect chronological ordering, ensuring zero target leakage across the 194 day validation window and 194 day test holdout window (`2015-11-11` to `2016-05-22`).

---

## 1. Setup

### 1.1 Requirements

* Python 3.12 to 3.14 (results recorded under Python 3.14)
* 8 GB RAM (to explore saved models and run the interactive UI) or 16 GB RAM (to execute the full retraining pipeline)
* ~8 GB free disk space when downloading pretrained models and datasets

### 1.2 Create the Python environment

Clone the repository and install pinned dependencies inside a virtual environment:

```powershell
git clone https://github.com/Shiva0025/Retail_Stock_Planning.git
cd Retail_Stock_Planning

python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

### 1.3 Download pretrained results

Trained model binaries, wide test predictions, and processed NumPy arrays total ~2.4 GB and are hosted on Google Drive (`configs/artifact_links.json`, checksums verified via `configs/artifacts_manifest.json`).

**Automatic download and verification:**

```bash
python scripts/get_artifacts.py --download
```

If downloading manually from the Google Drive folder (`https://drive.google.com/drive/folders/1Q0lyBo_yADIjGhJqh9_NL-J21Fpuumkc?usp=sharing`), place the `.zip` files inside `downloads/` without extracting them manually, then run:

```bash
python scripts/get_artifacts.py
```

The installer verifies every unpacked file against its SHA-256 checksum. You may delete `downloads/` afterwards.

### 1.4 Get the dataset

*(Optional if only exploring pretrained results through the Streamlit app; required for running unit tests or retraining.)*

Download the M5 Forecasting Accuracy CSV files from Kaggle (`https://www.kaggle.com/competitions/m5-forecasting-accuracy/data`) and extract them directly inside `Dataset/`:

```text
Dataset/
  calendar.csv
  sales_train_evaluation.csv
  sell_prices.csv
```

Verify your environment, installed artifacts, and dataset checksums:

```bash
python scripts/check_setup.py
```

### 1.5 Run the app

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser. The dashboard loads saved models and predictions (it never triggers training) across seven tabs: overview, forecast & stock explorer, live inference (both backtests and future 14 day forecasts), model comparison, feature/efficiency/error analyses, EDA & column audit, and CSV export.

### 1.6 Run the tests

Requires the `Dataset/` files:

```bash
python -m pytest -q
```

All 30 tests validate leakage isolation (perturbing outcomes and prices past `t - 14` leaves features and predictions unchanged), calendar lag alignment, split cutoffs, WAPE/NSC/WRMSSE formulas, complete test row coverage, model serialization, and all UI pages.

### 1.7 Retrain from scratch

For a quick verification run on a 300 series smoke subset (~3 minutes):

```bash
python scripts/run_stages.py configs/smoke.yaml all --force
```

To execute the full 12 stage pipeline across all 30,490 series (~12 hours on CPU, running each stage in an isolated subprocess to bound peak RAM around 5 GB):

```bash
python scripts/run_stages.py configs/full.yaml all
```

*(By design, the `final` stage refuses to overwrite existing test metrics unless `--force` is passed. Set `RSP_N_JOBS` to adjust CPU worker threads.)*

To rebuild `reports/final_report.md` from saved CSV and JSON outputs:

```bash
python scripts/build_report.py configs/full.yaml
```

---

## 2. Methodology Overview

* **Forecast (`ŷ`) and Decision (`q`):** Every series and test day receives both a sales point forecast (`ŷ`, evaluated by pooled WAPE) and a stocking quantity (`q`, evaluated by Normalized Stocking Cost). Alongside the baseline decision `q = ŷ`, we optimize a validation calibrated safety stock buffer `q = max(0, ŷ + k * rstd_28)` under asymmetric costs (`c_u = 2.0` per lost sale, `c_o = 1.0` per leftover unit).
* **Strict 14 Day Horizon Cutoff:** At target day `t`, outcome derived features (lags `14..364`, rolling statistics via cumulative sums, intermittency counters, cross store aggregates, and completed week sell prices) read solely up to `o = t - 14`. Calendar events and state SNAP flags for target `t` are used directly as known schedules.
* **Chronological Split (`D = 1,941` days):**
  * **Train (validation models):** targets `<= 2015-04-17` (sampled 300,000 rows from the trailing 730 days)
  * **Validation window:** `2015-05-01` to `2015-11-10` (194 days, full evaluation without subsampling)
  * **Final refit:** targets `<= 2015-10-28` (`T - 14`)
  * **Test holdout window:** `2015-11-11` to `2016-05-22` (194 days, 30,461 eligible series, `5,909,434` evaluated rows)
  * **Future horizon:** `2016-05-23` to `2016-06-05` (14 unseen forecast days)
* **Missing vs Zero Distinction:** Early days prior to a product's first price week (12.3M cells) are stored as `NaN` rather than filled with zero, separating unlisted periods from genuine zero sales (~59.6% of listed days).
* **Evaluated Models:** Moving average (28 day), Seasonal naive (`t - 14`), Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, Ridge, PCA + Ridge, and PCA + LightGBM.

---

## 3. Headline Results (Test Holdout Window)

Metrics reported over all `5,909,434` eligible test rows (`results/full/final/test_metrics.csv`):

| Model | Validation WAPE | Test WAPE | Test Bias | NSC (`q = ŷ`) | NSC Policy (`q = ŷ + kσ`) | `k` |
|---|---|---|---|---|---|---|
| **LightGBM** | 71.82% | **71.03%** | -22.94% | 1.1801 | **1.1299** | 0.4 |
| PCA + LightGBM | 71.86% | 71.31% | -28.33% | 1.2113 | 1.1386 | 0.4 |
| XGBoost | 74.20% | 72.45% | -26.81% | 1.2207 | 1.1545 | 0.5 |
| Random Forest | 77.13% | 76.82% | -1.29% | **1.1587** | 1.1463 | 0.2 |
| AdaBoost | 77.52% | 76.98% | -3.13% | 1.1704 | 1.1548 | 0.2 |
| Gradient Boosting | 77.67% | 77.16% | -2.78% | 1.1713 | 1.1546 | 0.2 |
| Moving average (28d) | 78.40% | 77.53% | -1.81% | 1.1720 | 1.1657 | 0.1 |
| Decision Tree | 78.94% | 78.19% | -2.42% | 1.1850 | 1.1694 | 0.2 |
| Ridge | 81.56% | 80.04% | -5.73% | 1.2293 | 1.2206 | 0.2 |
| PCA + Ridge | 81.54% | 80.05% | -5.73% | 1.2294 | 1.2207 | 0.2 |
| Seasonal naive (`t - 14`) | 91.32% | 91.83% | -1.13% | 1.3831 | 1.3782 | 0.2 |

Full ablation, scaling, error analysis, WRMSSE evaluations, and figures are compiled in [PID 3_WhatsUp.pdf](PID%203_WhatsUp.pdf) and [reports/final_report.md](reports/final_report.md).

---

## 4. Repository Structure

```text
app/                Streamlit interactive dashboard (streamlit_app.py)
configs/            Pipeline YAML specs (full.yaml, smoke.yaml) and artifact manifests
reports/            Markdown report source, diagnostic plots, summary tables, UI screenshots
results/full/       Validation summaries, frozen_spec.json, final test metrics, analysis CSVs
scripts/            Setup checks, artifact downloader, stage runner, report builder, screenshot tool
src/rsp/            Core pipeline package (data, eda, features, models, policy, metrics, forecast, analysis)
tests/              Automated unit and integration tests (leakage, splits, metrics, artifacts, UI)
PID 3_WhatsUp.pdf   Final project submission report (generated from reports/final_report.md)
```

---

## 5. Reproducibility Notes

* Seed `42` is fixed across row sampling, PCA projections, and model estimators.
* Hardware used for recorded timings: Intel Core i5-12450H (12 threads), 14.6 GB RAM, CPU only.
* Data integrity and saved model checkpoints are verified via SHA-256 hashes in `results/full/data_validation.json` and `configs/artifacts_manifest.json`.
