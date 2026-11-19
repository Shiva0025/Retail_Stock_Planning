# Kaggle M5-Accuracy submission

`submission.csv` is a ready-to-submit file for <https://www.kaggle.com/competitions/m5-forecasting-accuracy>
(late submissions are still scored). It is produced by `make_submission.py` from our pipeline:
the frozen LightGBM hyperparameters, with the same features and leakage-safe construction.

## How to submit

Website: competition page → **Late Submission** → upload `kaggle/submission.csv`.

Or with the Kaggle CLI (needs your API token in `~/.kaggle/kaggle.json`):
```bash
pip install kaggle
kaggle competitions submit -c m5-forecasting-accuracy -f kaggle/submission.csv -m "IIITB project: LightGBM h14+h28"
```
Kaggle then shows two scores (lower is better):
* **Public** = `_validation` rows (d_1914–d_1941)
* **Private** = `_evaluation` rows (d_1942–d_1969), the official final ranking

## Regenerate
```bash
systemd-run --user --scope -p MemoryMax=5G .venv/bin/python kaggle/make_submission.py   # ~1.5 min, peak ~4.7 GB
```

## How the 28-day Kaggle horizon is handled

Kaggle uses **one origin and 28 days ahead**, while our project forecasts each day exactly 14 days ahead.
For origin O, day O+k uses:
* the 14-day model for F1–F14 (features end at t−14 ≤ O)
* a 28-day-lag model for F15–F28 (features end at t−28 ≤ O)

Both are trained only on targets ≤ O. The `_validation` forecasts therefore never saw d_1914–d_1941, so the local score below is honest.

## Kaggle result (submitted by the team)

| Split | Days | WRMSSE (lower is better) |
|---|---|---|
| Public (`_validation`) | d_1914–d_1941 | **0.89904** |
| **Private** (`_evaluation`, official ranking) | d_1942–d_1969 | **0.69985** |
| Competition winner (private) | | 0.52043 |

After the full retrain from scratch (2026-11-19) the regenerated `submission.csv` is identical to the submitted one, so the
scores above are unchanged. Our local WRMSSE implementation gave 0.89912 for the public split. It matches Kaggle to four decimals; the tiny difference comes from
rounding the CSV to 4 decimals, so the metric code is validated. The private score is a genuine out-of-sample result.

## Local score on the `_validation` rows (official WRMSSE, 12 levels)

See `local_score.json`.

| Forecast | WRMSSE (lower is better) |
|---|---|
| Ours (LightGBM, h14 + h28) | **0.899** |
| 28-day moving average (reference) | 1.082 |

For orientation, M5 winning solutions scored about 0.52 on the private set. Typical simple benchmarks are about 0.85–1.0.

**Why we are mid-table, and what it says about the model.** WRMSSE weights the aggregated levels (total, state, store, …)
as much as item level. Our model was tuned for **item-level WAPE**. On zero-heavy items, WAPE rewards forecasting
slightly low, so the model under-forecasts total sales by 11.6% in d_1914–d_1941 (−9% bias on our own test window).
That aggregate bias is what WRMSSE punishes most: levels 1–5 score ≈0.90–0.95, the item levels ≈0.85.
We did **not** tune anything against this score. A bias correction chosen on our validation window would be the obvious next step.

This Kaggle score is an **extra check** with a different metric and protocol. It is not one of the project's official results,
which follow the problem statement (14-day rule, last 10% test window, WAPE).
