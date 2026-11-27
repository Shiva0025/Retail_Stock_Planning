# Course-staff clarifications (record)

The supplied `Retail_Stock_Planning_Problem_statement.pdf` (2 pages, 6 sections) names NSC but says its formula is not
provided, and the marking scheme says "Boosting Algorithms (all prescribed types)" without listing them. The team
obtained the following clarifications. **The original screenshots / messages must be added to this folder by the team**
(the files named below), so the clarifications can be shown in the viva.

## 1. NSC — Normalised Stocking Cost (decision metric)

* Source: newer problem-statement text, section **"7.2 Decision metric: Normalised Stocking Cost (NSC)"**, shared by the team
  on 2026-11-19 as a screenshot.
* Content (verbatim from the screenshot):
  > Running out of stock costs more than overstocking. Every team uses the same costs:
  > Cost per unit **short** (demand not met): c_u = 2 · Cost per unit **left over** (stock unsold): c_o = 1
  > NSC = ( c_u · Σ max(y − q, 0) + c_o · Σ max(q − y, 0) ) / Σ y
* Implementation: `src/rsp/metrics.py::nsc` (identical formula; unit-tested).
* **Team to add:** `nsc_section_7_2.png` (the screenshot) or the newer problem-statement PDF.

## 2. Boosting algorithms ("all prescribed types")

* Source: the TA's reply, relayed by the team on 2026-11-19: use **AdaBoost, Gradient Boosting, XGBoost and LightGBM**
  (CatBoost and HistGradientBoosting, which we had added, were to be removed).
* Implementation: `src/rsp/models.py` (`BOOSTING`).
* **Team to add:** `ta_boosting_message.png` (screenshot of the TA's message).

## 3. Additional metrics

* Source: the TA's reply, relayed by the team on 2026-11-19: *"U can use this and other metrics of ur choise"*.
* Use: WRMSSE (official M5 metric) reported as a supporting metric only; WAPE stays primary, NSC the decision metric.
* **Team to add:** `ta_metrics_message.png`.

## 4. Using actual (test-window) sales as lagged inputs — no recursive forecasting needed

* Question asked by the team (2026-11-26): may test-day forecasts use *actual* sales that are at least 14 days old (including
  sales inside the test window), or must the test window be forecast recursively / from a single origin?
* TA's reply (WhatsApp, 2026-11-26, verbatim):
  > say u want to predict on day 30
  > u can only see day 1 to day 26th
  > but all information
  > within that window
* Interpretation: everything known up to the information cutoff, **including actual sales**, may be used; nothing after it.
  The TA's numbers illustrate a cutoff; under our problem statement's 14-day rule the cutoff for day 30 is day 16
  (30 − 14), which is what the pipeline implements (`src/rsp/features.py`, leakage test in `tests/test_features_leakage.py`).
* Consequence: direct (non-recursive) forecasting with actual lagged sales is the intended protocol; no change needed.
* **Team to add:** `ta_cutoff_message.png` (screenshot of this chat).
