# Retail Stock Planning — "How many should we stock?"

For every product in every store (a **series**) and every day *t*, this project predicts how many units will sell (**ŷ**)
and decides how many units to stock (**q**), using **only information available 14 days earlier** (the problem statement's
14-day rule). Data: the M5 daily Walmart dataset (30,490 series, 2011-01-29 → 2016-05-22).

You can use it in two ways:

* **Look at the results and use the app** (about 30 minutes): download the pre-trained results from Google Drive. No training,
  no dataset and no Kaggle account needed.
* **Retrain everything yourself** (about 12 hours): download the dataset from Kaggle and run the pipeline. You get the same numbers.

---

## Contents

1. [Setup (start here)](#1-setup-start-here)
   1. [What you need](#11-what-you-need)
   2. [Install Python and Git](#12-install-python-and-git)
   3. [Download the project](#13-download-the-project)
   4. [Create the Python environment](#14-create-the-python-environment)
   5. [Download the pre-trained results](#15-download-the-pre-trained-results)
   6. [Get the dataset (only for retraining and tests)](#16-get-the-dataset-only-for-retraining-and-tests)
   7. [Check your setup](#17-check-your-setup)
   8. [Run the app](#18-run-the-app)
   9. [Run the tests](#19-run-the-tests)
   10. [Retrain from scratch (optional)](#110-retrain-from-scratch-optional)
   11. [Rebuild the report (optional)](#111-rebuild-the-report-optional)
   12. [Troubleshooting](#112-troubleshooting)
2. [Project overview](#2-project-overview)
   1. [Documents in this repository](#21-documents-in-this-repository)
3. [Results](#3-results)
   1. [Run history](#31-run-history)
4. [How the pipeline works](#4-how-the-pipeline-works)
   1. [Data windows](#41-data-windows)
   2. [Pipeline stages](#42-pipeline-stages)
5. [Outputs](#5-outputs)
6. [Reproducibility](#6-reproducibility)
7. [Project layout](#7-project-layout)
8. [Known limitations and clarifications](#8-known-limitations-and-clarifications)
9. [For maintainers: publishing the pre-trained results](#9-for-maintainers-publishing-the-pre-trained-results)

---

## 1. Setup (start here)

Follow the steps in order. Every command is typed into a **terminal**:

* **Windows:** press the Windows key, type `PowerShell`, press Enter.
* **macOS:** press Cmd + Space, type `Terminal`, press Enter.
* **Linux:** open "Terminal" from the applications menu.

Copy each command, paste it into the terminal, and press Enter. Wait until it finishes (the prompt comes back) before the next one.

### 1.1 What you need

| | To use the app (pre-trained results) | To retrain everything |
|---|---|---|
| Operating system | Windows 10/11, macOS 14 or newer, or Linux | same |
| Memory (RAM) | 8 GB | 16 GB recommended (each step needs up to ~5 GB) |
| Free disk space | 8 GB | 10 GB |
| Internet download | ~2.2 GB (results) + ~0.5 GB (Python packages) | + 48 MB (dataset) |
| Time | ~30 minutes | ~12 hours of computing (can run overnight) |
| Accounts | none (a Google account is *not* needed to download) | a free **Kaggle** account for the dataset |

### 1.2 Install Python and Git

**Python 3.14** is recommended (the results were produced with it; 3.12 and 3.13 also work).

* **Windows:** download Python 3.14 from <https://www.python.org/downloads/>, run the installer and **tick
  "Add python.exe to PATH"** on the first screen. Install Git from <https://git-scm.com/download/win> (keep all default options).
* **macOS:** download Python 3.14 from <https://www.python.org/downloads/> and run the installer. Git: run `xcode-select --install`
  in the terminal and click "Install".
* **Linux (Ubuntu/Debian):** `sudo apt install python3 python3-venv git` (if your distribution has an older Python, install 3.14 with
  your package manager, `pyenv` or `uv`).

Check that it worked (close and reopen the terminal first):

```bash
python --version        # Windows
python3 --version       # macOS / Linux
git --version
```

You should see `Python 3.14.x` (or 3.12/3.13) and a Git version.

### 1.3 Download the project

```bash
git clone https://github.com/Shiva0025/Retail_Stock_Planning.git
cd Retail_Stock_Planning
```

All later commands must be run **inside this `Retail_Stock_Planning` folder**. (No Git? On the GitHub page click
**Code → Download ZIP**, unzip it, and open a terminal in that folder.)

### 1.4 Create the Python environment

This creates a private folder `.venv` with the exact package versions used for the results, so nothing else on your computer is changed.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

If PowerShell says *"running scripts is disabled on this system"*, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and run `.venv\Scripts\Activate.ps1` again.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

When the environment is active, your prompt starts with `(.venv)`. **Every time you open a new terminal**, go to the project
folder and activate it again (`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on macOS/Linux).
From here on, all commands are the same on every operating system.

### 1.5 Download the pre-trained results

The trained models and predictions are about 2.4 GB, which is too big for GitHub, so they are on Google Drive as two zip files:

| File | Size | Needed? | Contains |
|---|---|---|---|
| `rsp_full_v2_core.zip` | 1.63 GB | **yes** | trained models, all predictions, processed data (`artifacts/full/{models,predictions,data}`) |
| `rsp_full_v2_features.zip` | 0.51 GB | optional | cached feature tables (`artifacts/full/features`); only saves time when re-running analyses |

**Google Drive folder:** https://drive.google.com/drive/folders/1Q0lyBo_yADIjGhJqh9_NL-J21Fpuumkc?usp=sharing

**Option A — automatic (one command):**

```bash
python scripts/get_artifacts.py --download
```

**Option B — by hand:**

1. Open the Google Drive link above, right-click each zip file → **Download** (if Google warns that it "can't scan the file for
   viruses", click **Download anyway**; the files are checked in step 3).
2. In the project folder, create a folder named `downloads` and move the downloaded zip file(s) into it.
   **Do not unzip them yourself.**
3. Run:

   ```bash
   python scripts/get_artifacts.py
   ```

Either way the script checks the zip's fingerprint (SHA-256), unpacks it into `artifacts/full/`, and then checks the fingerprint of
**every** unpacked file against `configs/artifacts_manifest.json`. When it prints `all ... files are byte-identical to the original
run`, you have exactly the same models and predictions as the authors. You can delete the `downloads` folder afterwards.

### 1.6 Get the dataset (only for retraining and tests)

**Skip this step if you only want to use the app.** The dataset is not in this repository: it is distributed by Kaggle under the
M5 competition's rules, so everyone downloads it from Kaggle:

1. Create a free account at <https://www.kaggle.com> and sign in.
2. Open <https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules>, click **"Late Submission"** or
   **"I Understand and Accept"** to accept the competition rules (required before Kaggle lets you download; the competition is closed,
   accepting is still possible).
3. Open <https://www.kaggle.com/competitions/m5-forecasting-accuracy/data> and click **"Download All"** (a 48 MB file
   `m5-forecasting-accuracy.zip`).
4. In the project folder, create a folder named exactly **`Dataset`** (capital D) and unzip the file into it, so that you have:

   ```
   Retail_Stock_Planning/
   └── Dataset/
       ├── calendar.csv
       ├── sales_train_evaluation.csv
       ├── sell_prices.csv
       └── (sales_train_validation.csv, sample_submission.csv: not used, can stay)
   ```

   Windows: right-click the zip → **Extract All…** → choose the `Dataset` folder. macOS: double-click the zip, then move the
   CSV files into `Dataset`. Make sure the CSV files are directly inside `Dataset`, not in a sub-folder.

*Alternative for command-line users:* with the Kaggle CLI configured (`pip install kaggle`, API token in `~/.kaggle/kaggle.json`):
`kaggle competitions download -c m5-forecasting-accuracy -p Dataset` and unzip it inside `Dataset`.

The next step checks that your files are byte-identical to the ones we used.

### 1.7 Check your setup

```bash
python scripts/check_setup.py
```

It checks Python, the packages, the dataset (fingerprints compared with the original files), the pre-trained results, RAM and disk
space, and prints `[OK]`, `[NOTE]` or `[FIX]` with the exact fix for anything that is wrong. `[NOTE]` lines are information only.
For a full byte-by-byte check of the installed results: `python scripts/get_artifacts.py --verify`.

### 1.8 Run the app

```bash
streamlit run app/streamlit_app.py
```

Your browser opens <http://localhost:8501> (if not, open that address yourself). If the terminal asks for an e-mail address,
just press Enter. The app has 7 pages (left sidebar): overview, forecast & stock explorer, live inference, model comparison,
analyses, data & EDA, export. It never trains anything; it only reads the saved results. To stop it, press **Ctrl + C** in the terminal.

Live inference works for any day in the test window (2015-11-11 → 2016-05-22, a "historical backtest" with the actual value shown)
and for the 14 days after the data ends (2016-05-23 → 2016-06-05, a "genuine future forecast").

### 1.9 Run the tests

Needs the dataset (step 1.6). Takes about 1 minute.

```bash
python -m pytest -q
```

Expected last line: `30 passed`. The tests cover the leakage check (changing all sales and prices after the forecast origin leaves
features and predictions unchanged), lags, split boundaries, metrics, q = ŷ, full test coverage, model save/load, the equality of
app inference and saved predictions, and every app page. They run on a small built-in configuration (`configs/smoke.yaml`) and do
not touch the full results.

### 1.10 Retrain from scratch (optional)

Needs the dataset (step 1.6). You do **not** need the Google Drive files for this.

1. **Quick check first (about 3 minutes, < 1 GB RAM)**: runs every step on 300 series with tiny models. These numbers are
   **not** project results; it only proves that everything works on your computer.

   ```bash
   python scripts/run_stages.py configs/smoke.yaml all --force
   ```

2. **Full run (about 12 hours; leave the computer on and plugged in; close other heavy programs):**

   ```bash
   python scripts/run_stages.py configs/full.yaml all
   ```

   Each of the 12 steps runs in its own process, one after another, and saves its results, so peak memory stays at about 5 GB.
   If it stops (power cut, error, you pressed Ctrl + C), **run the same command again**: finished steps are kept and it continues.
   On Linux it also puts each step under a hard 5 GB memory limit, so only the pipeline (never your desktop) is stopped if memory
   runs out (change with the environment variable `RSP_MEM_MAX`, e.g. `RSP_MEM_MAX=8G`).

   Approximate durations on a 12-thread laptop: tune 5.6 h, ablation 1.1 h, efficiency scaling 4.5 h (training-size study up to
   3M rows), final test scoring 35 min, everything else a few minutes.

**If you already installed the pre-trained results:** the `final` step refuses to overwrite existing test results (this protects
the "score the test set once" rule). Retrain into a fresh folder instead: delete or rename `artifacts/full` and `results/full`
first (or keep both and compare with `git diff results/full` afterwards).

**Will I get the same numbers?** Yes, with the package versions from `requirements-lock.txt`: seed 42 is used everywhere, and we
verified that refitting the frozen LightGBM and XGBoost models with 8 or 4 CPU threads reproduces the saved models' predictions
(largest difference 7·10⁻¹⁶). Worker threads default to "your CPU count − 4"; set `RSP_N_JOBS` to change it
(e.g. `RSP_N_JOBS=8`; PowerShell: `$env:RSP_N_JOBS=8`). Only measured **times** and **memory** in the efficiency analysis will differ,
because they depend on your hardware.

### 1.11 Rebuild the report (optional)

The final report (`reports/final_report.md` and `.pdf`) is already in the repository. To rebuild it from the results files:

```bash
python scripts/build_report.py configs/full.yaml
```

Optional extras:

* **App screenshots for the report:** `python -m playwright install chromium`, then `python scripts/ui_screenshots.py configs/full.yaml`.
* **PDF:** needs [pandoc](https://pandoc.org/installing.html) and a LaTeX system with `xelatex` and the DejaVu fonts
  (Windows/macOS: install MiKTeX or MacTeX; Linux: `sudo apt install pandoc texlive-xetex fonts-dejavu`). Then:

  ```bash
  cd reports
  pandoc final_report.md -o final_report.pdf --pdf-engine=xelatex -V mainfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" -V geometry:margin=1.8cm -V documentclass=extarticle -V fontsize=9pt --toc
  ```

### 1.12 Troubleshooting

| Problem | Solution |
|---|---|
| `python` / `python3` is "not recognized" or "not found" | Reinstall Python and tick "Add python.exe to PATH" (Windows); close and reopen the terminal. On macOS/Linux use `python3`. |
| PowerShell: "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`. |
| `pip install -r requirements-lock.txt` fails with "No matching distribution" | Your Python is older than 3.12 or your macOS older than 14. Install Python 3.14. As a last resort use `python -m pip install -r requirements.txt` (newest compatible versions; the app works, retrained numbers may differ slightly). |
| The app says "Required pipeline artifacts are missing" | Step 1.5 is not done, or you are not in the project folder. Run `python scripts/check_setup.py`. |
| `get_artifacts.py` says a zip "is damaged or incomplete" | The download was interrupted. Delete the zip from `downloads/` and download it again. |
| `get_artifacts.py --download`: Google Drive "quota exceeded" / too many downloads | Wait a few hours, or download by hand (step 1.5, option B). |
| `ModuleNotFoundError: No module named 'rsp'` | The environment is not active, or `python -m pip install -e .` was skipped (step 1.4). |
| `FileNotFoundError: ... Dataset/calendar.csv` | The CSV files are not directly in `Dataset/` (step 1.6). |
| The app's port is busy | `streamlit run app/streamlit_app.py --server.port 8502` and open <http://localhost:8502>. |
| A retraining step was killed / "MemoryError" | Close other programs and run the same command again (it resumes). On Linux you can raise the cap: `RSP_MEM_MAX=8G python scripts/run_stages.py configs/full.yaml all`. |
| `final` refuses to run ("test results already exist") | Intended protection; see "If you already installed the pre-trained results" in step 1.10. |
| Shell scripts fail with `\r` errors on Windows | Not needed on Windows: use `python scripts/run_stages.py` (the `.sh` script is Linux-only). |

---

## 2. Project overview

* **ŷ** — forecast of units sold on day *t*, scored with **WAPE** (primary metric).
* **q** — units to stock for day *t*, scored with **NSC** (official decision metric). The baseline **q = ŷ** is always reported;
  a safety-stock policy q = max(0, ŷ + k·σ₂₈) with k chosen on validation is reported separately.
* The decision for day *t* is made at the end of day *t − 14*; nothing after that day is used (proved by a unit test).
* Test set = the **latest 10%** of days (n_test = round(0.10 × 1941) = 194 days), used only for the final scoring with frozen choices.
* Models: Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM (the boosting set specified by the TA),
  PCA + Ridge and PCA + LightGBM (with Ridge / LightGBM as the no-PCA comparison), and two simple baselines.
* Analyses: A (feature ablation), C (efficiency), E (error analysis). Supporting metric: WRMSSE.

### 2.1 Documents in this repository

| Document | Purpose |
|---|---|
| `reports/final_report.md` / `.pdf` | final report with all results, figures and app screenshots |
| `REQUIREMENTS_CHECKLIST.md` | every requirement → implementation → evidence → status |
| `IMPLEMENTATION_PLAN.md` | pipeline design and protocol (written before coding) |
| `PROJECT_WALKTHROUGH.md` | explanation for all team members + likely viva questions |
| `VIVA_GUIDE.md` / `.pdf` | simple viva preparation: story, models, metrics, results, 74 questions with answers, cheat-sheet |
| `reports/presentation_outline.md` | slide outline and live demo sequence |
| `docs/evidence/COURSE_CLARIFICATIONS.md` | the course staff's clarifications (NSC, boosting set, metrics, cutoff) |
| `Retail_Stock_Planning_Problem_statement.pdf`, `Evaluation and Marking Scheme.pdf` | the course documents |

---

## 3. Results

Metrics: **WAPE** = Σ|y − ŷ| / Σy (primary). **NSC** = (c_u·Σmax(y − q, 0) + c_o·Σmax(q − y, 0)) / Σy with c_u = 2, c_o = 1
(official decision metric). Lower is better for both.

| Model | Validation WAPE | **Test WAPE** | NSC (q = ŷ) | NSC (q = ŷ + kσ) | Test bias |
|---|---|---|---|---|---|
| **LightGBM** (selected on validation) | 71.82% | **71.03%** | 1.180 | **1.130** | −22.9% |
| PCA + LightGBM | 71.86% | 71.31% | 1.211 | 1.139 | −28.3% |
| XGBoost | 74.20% | 72.45% | 1.221 | 1.155 | −26.8% |
| Random Forest | 77.13% | 76.82% | **1.159** | 1.146 | −1.3% |
| AdaBoost | 77.52% | 76.98% | 1.170 | 1.155 | −3.1% |
| Gradient Boosting | 77.67% | 77.16% | 1.171 | 1.155 | −2.8% |
| Moving average (baseline) | 78.40% | 77.53% | 1.172 | 1.166 | −1.8% |
| Decision Tree | 78.94% | 78.19% | 1.185 | 1.169 | −2.4% |
| Ridge / PCA + Ridge | 81.56% / 81.54% | 80.04% / 80.05% | 1.229 | 1.221 | −5.7% |
| Seasonal naive (baseline) | 91.32% | 91.83% | 1.383 | 1.378 | −1.1% |

LightGBM is best on WAPE (primary) and on NSC with the safety-stock policy (decision metric). It under-forecasts total demand,
so with q = ŷ Random Forest has the lowest NSC, and on WRMSSE (supporting) the nearly unbiased sklearn trees rank best (report §6.2, §6.4).
Sources: `results/full/validation/validation_summary.csv`, `results/full/final/test_metrics.csv`; full discussion in `reports/final_report.pdf`.

### 3.1 Run history

Disclosed in report §10. v1 (2026-11-19) → an exact from-scratch reproduction of v1 (identical metrics) →
**v2 (official, 2026-11-27)**: wider hyperparameter grids for every model, declared in `configs/full.yaml` before running (v1 grids:
`configs/full_v1.yaml`, v1 summary results: `results/full_v1/`). v2 fixed AdaBoost (v1 test WAPE 131.11% because its grid fixed
learning rate 0.5 and linear loss) and lowered LightGBM's test WAPE from 73.04% to 71.03%, at the cost of more under-forecasting
(NSC with policy 1.124 → 1.130). Selection always uses validation WAPE only.

**Kaggle check (outside the project).** As an informal side check, the same features and LightGBM settings (v1) were also submitted
once to the Kaggle *M5 Forecasting – Accuracy* competition (late submission; Kaggle's own protocol and WRMSSE metric). Scores:
**private 0.69985**, public 0.89904 (competition winner: 0.52043). This is not part of the project's protocol or results, and the
submission code is not included in this repository.

---

## 4. How the pipeline works

```
validate data → calendar & split (D=1941, n_test=194) → EDA (dev only) → column audit
→ leakage-safe features at origin t−14 → chronological tuning on validation
→ benchmark (DT, RF, 4 boosting: AdaBoost/GBR/XGBoost/LightGBM, PCA pipelines, baselines) → stock-policy selection
→ analyses A (ablation) · C (efficiency) · E (errors) → FREEZE → final test run (latest 10%)
→ saved models/predictions/report → Streamlit UI (reads artifacts, never trains)
```

### 4.1 Data windows

| Window | Dates | Use |
|---|---|---|
| Training for validation models | targets 2011-01-29 → 2015-04-17 (sampled 300k rows from the last 730 days) | fit |
| Validation | 2015-05-01 → 2015-11-10 (194 days) | tuning, policy k, analyses |
| Final refit | targets ≤ 2015-10-28 (= test start − 14) | frozen final models |
| **Test** | **2015-11-11 → 2016-05-22, n_test = round(0.10 × 1941) = 194** | final scoring only, with frozen choices |
| Future | 2016-05-23 → 2016-06-05 | genuine forecasts (no actuals) |

### 4.2 Pipeline stages

Run with `python scripts/run_stages.py <config> <stage> [<stage> ...]` (or `all`), or one stage at a time with
`python -m rsp.cli <stage> --config configs/full.yaml`. On Linux, `scripts/run_capped.sh <config> <stages...>` does the same as
`run_stages.py` under the memory cap.

| Stage | What it does | Main outputs |
|---|---|---|
| `prepare` | validate CSVs (incl. SHA-256), build arrays, split | `artifacts/full/data/`, `results/full/data_validation.json` |
| `eda` | development-only EDA | `reports/figures/eda_*.png`, `results/full/eda/` |
| `tune` | grid per model, chronological validation | `results/full/validation/{tuning_log,validation_summary}.csv` |
| `ablation` | analysis A | `results/full/analysis/ablation/` |
| `efficiency_scaling` | analysis C: training-size scaling 25k → 3M rows | `results/full/analysis/efficiency/scaling_results.csv` |
| `freeze` | choose policy k per model and the preferred model; write the frozen spec | `results/full/frozen_spec.json` |
| `final` | refit at T−14, **single** test evaluation | `results/full/final/`, `artifacts/full/{models,predictions}/` |
| `future` | genuine 14-day forecasts after the last data date | `artifacts/full/predictions/future/` |
| `efficiency` | analysis C: inference time, size, complexity | `results/full/analysis/efficiency/efficiency_table.csv` |
| `errors` | analysis E (validation + descriptive test) | `results/full/analysis/errors/` |
| `wrmsse` | supporting metric WRMSSE (official M5 metric), all models | `results/full/analysis/wrmsse/` |
| `report` | report figures and tables | `reports/figures/`, `reports/tables/` |

`final` refuses to run without a frozen spec, and refuses to run again once test results exist (unless `--force`, which is for
exact reproduction only).

---

## 5. Outputs

* Predictions: `artifacts/full/predictions/test/<model>.parquet` with `series_id, item_id, store_id, dept_id, cat_id,
  state_id, target_date, forecast_origin, model, y_hat, q_baseline, q_policy, y, evaluated` (`evaluated = False` for the 29 series
  that launch inside the test window: predicted but not scored); `.../future/<model>.parquet` (no `y`, genuine future forecasts).
* Models: `artifacts/full/models/final/<model>.joblib`.
* Metadata: `results/full/run_metadata.json` (stage status, hardware, versions), `results/full/frozen_spec.json`
  (hyperparameters, features, policy, seeds, split), `results/full/data_validation.json` (data checks and SHA-256).

---

## 6. Reproducibility

* Seed 42 everywhere (row sampling, models, PCA). Hyperparameter grids are declared in `configs/full.yaml` before running.
* Exact package versions: `requirements-lock.txt` (installs on Linux, Windows and macOS 14+, Python 3.12–3.14).
* Dataset files are identified by SHA-256 (`results/full/data_validation.json`; checked by `scripts/check_setup.py`).
* Pre-trained results are identified file by file by SHA-256 (`configs/artifacts_manifest.json`; checked by `scripts/get_artifacts.py`).
* The whole v1 pipeline was re-run from scratch and reproduced every metric exactly; refitting the final LightGBM/XGBoost models with
  a different number of threads reproduces their predictions (difference ≤ 7·10⁻¹⁶).
* Measured times and memory (efficiency analysis) depend on the hardware: Intel i5-12450H, 12 threads, 14 GB RAM, no GPU.

---

## 7. Project layout

```
src/rsp/            data.py (validation, split) · features.py (leakage-safe, origin t−14) · models.py · pipeline.py (tune/freeze/final)
                    metrics.py (WAPE, NSC, WRMSSE) · policy.py (q = ŷ, q = ŷ + kσ) · forecast.py (app inference) · eda.py · audit.py
src/rsp/analysis/   ablation.py (A) · efficiency.py + memprobe.py (C) · errors.py (E) · wrmsse_eval.py
app/                streamlit_app.py (7 pages)
configs/            full.yaml (official v2) · full_v1.yaml · smoke.yaml · artifacts_manifest.json · artifact_links.json
scripts/            check_setup.py · get_artifacts.py · run_stages.py · run_capped.sh (Linux) · build_report.py · ui_screenshots.py
                    bundle_artifacts.py (maintainers)
tests/              30 tests (leakage, lags, split, metrics, coverage, model I/O, app)
results/full/       metrics, tables, frozen_spec.json, run_metadata.json (small; in git)   results/full_v1/: v1 summary
reports/            final_report.md/.pdf · figures/ · tables/ · screenshots/ · presentation_outline.md
docs/evidence/      course staff clarifications
not in git:         Dataset/ (Kaggle) · artifacts/ (Google Drive) · downloads/ · dist/ · logs/ · .venv/
```

---

## 8. Known limitations and clarifications

1. **NSC** uses the official course definition: NSC = (c_u·Σmax(y−q,0) + c_o·Σmax(q−y,0)) / Σy with c_u = 2, c_o = 1.
   We also report a sensitivity table over other cost ratios, as a check only.
2. **Boosting set** as specified by the TA: AdaBoost, Gradient Boosting, XGBoost, LightGBM. HistGradientBoosting and CatBoost were run
   in an earlier version and removed on that instruction.
3. **Refit vs. cutoff.** The statement allows refitting on all development data but also forbids information after t−14. We use the
   conservative reading: final models are fitted on development targets ≤ T−14. Lag inputs are refreshed with actual sales as they
   become ≥ 14 days old (confirmed by the TA; `docs/evidence/COURSE_CLARIFICATIONS.md` §4).
4. Models are trained on a seeded 300k-row sample. The scaling study (up to 3M rows) showed at most 0.82 pp gain for any model and
   losses for the boosters. Evaluation is never subsampled.
5. Prices: we use the last *completed* price week at the origin (M5 prices are weekly averages); planned future prices are not assumed.
6. LightGBM under-forecasts total demand (bias −22.9%); this costs NSC with q = ŷ and WRMSSE (report §6.2, §6.4).

---

## 9. For maintainers: publishing the pre-trained results

Only needed when the results change (for example after a new full run).

1. Build the zips and the checksum manifest:

   ```bash
   python scripts/bundle_artifacts.py
   ```

   This writes `dist/rsp_full_v2_core.zip`, `dist/rsp_full_v2_features.zip` and `configs/artifacts_manifest.json`.
2. Upload both zips to one Google Drive folder. Right-click each file → **Share** → **General access: Anyone with the link** (Viewer).
3. Paste each file's share link into `configs/artifact_links.json` (`core`, `features`) and the folder link into section 1.5 of this README.
4. Commit and push `configs/artifacts_manifest.json`, `configs/artifact_links.json` and `README.md`. Never commit the zips or the dataset.
