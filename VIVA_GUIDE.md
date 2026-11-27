# VIVA GUIDE — Retail Stock Planning ("How many should we stock?")

*Everything you need for the viva in one place, explained simply. Every number here comes from our real full-run result files.*

**How to use this file**

1. Read Part A (the story) until you can tell it without looking.
2. Learn the numbers cheat-sheet (Part E).
3. Practise the questions in Part D out loud with a teammate. Cover the answer and try first.

---

# PART A — The story (explained like you're 13)

## A1. The problem in one picture

Imagine you run a shop. Every evening you must decide how many packets of biscuits to put on the shelf for **two weeks later**,
because the truck needs 14 days to deliver.

* Put **too few** → customers find an empty shelf → you **lose sales** (bad: costs **2** points per missing unit).
* Put **too many** → leftovers sit there (or food spoils) → you **waste money** (less bad: costs **1** point per extra unit).

Our project does this for **30,490 "shelves"** (3,049 Walmart products × 10 stores), **every day**.

For each product, store and day *t* we produce **two numbers**:

| Symbol | Name | Kid version |
|---|---|---|
| **ŷ** ("y-hat") | forecast | "I think **3.4** packets will sell on day t" |
| **q** | stock decision | "So I will put **4.6** packets on the shelf" |

ŷ is a **guess about the world**. q is a **decision** we make *because of* that guess, and also because running out costs more than leftovers.

## A2. The golden rule: the 14-day rule

> To predict day **t**, you may only use what you knew at the **end of day t − 14**.

That moment is called the **forecast origin**.

```
 ... past sales ... | origin (t−14) | 13 days we can NOT see yet | day t (predict this)
      allowed ✅          allowed ✅            forbidden ❌                 target 🎯
```

**Allowed** for day t:

* sales up to t − 14
* the **calendar** of day t (weekday, holidays, SNAP days), because calendars are printed in advance
* fixed facts (store, category, department)

**Forbidden**:

* sales on days t − 13 … t
* any average or statistic that includes those days

Using forbidden information is called **leakage** (cheating with the future). A model that leaks looks great in testing and then fails in real life.

## A3. The data

* **M5 dataset** (Walmart, USA): 3 states (CA, TX, WI), 10 stores, 3 categories (FOODS, HOBBIES, HOUSEHOLD), 7 departments, 3,049 items.
* **1,941 days**: 2011-01-29 → 2016-05-22. Daily data, as the problem statement requires.
* Files:
  * `sales_train_evaluation.csv`: 30,490 rows, one per product-store, with 1,941 day columns
  * `calendar.csv`: 1,969 days with weekday, events and SNAP flags
  * `sell_prices.csv`: 6.84 million weekly prices
* As daily rows: 30,490 × 1,941 = **59,181,090** cells:
  * **46,881,677 valid observations**
  * **12,299,413 missing**: the product wasn't sold in that store yet

**Missing ≠ zero (important!)**

* **Zero:** the product was on the shelf and nobody bought it. This is real information.
* **Missing:** the product was *not on the shelf yet*. The raw file shows 0, but that zero is fake.
* **How we told them apart:** every unit ever sold falls in a week that has a price record, and price records never have gaps
  after they start. So the days before an item's first price week = "not listed" = **missing**. We never treat these as zero sales.

## A4. Splitting the data (by date, never randomly)

| Part | Days | Dates | Used for |
|---|---|---|---|
| Training part | 1,553 (80%) | 2011-01-29 → 2015-04-30 | history for features + the pool training rows are sampled from (see note) |
| Validation | 194 (10%) | 2015-05-01 → 2015-11-10 | choosing models, settings and k |
| **Test** | **194 (10%)** | **2015-11-11 → 2016-05-22** | **final score only, with frozen choices** |

**Careful — "training part" ≠ "rows the model learned from".** The models do **not** learn from all 1,553 days.
Each model learns from a seeded sample of **300,000** (series, day) rows whose target days lie in the **last 730 days before
the cutoff**:
* models used for validation: target days **2013-04-18 → 2015-04-17**;
* final models: target days **2013-10-29 → 2015-10-28**, so they also learn from most of the validation period.

The older days (2011–2013) are still used, as *history* for the lag and rolling features.

* **n_test = round(0.10 × 1,941) = round(194.1) = 194** days: the **latest** 10%, exactly as the problem statement says.
* **Why not random?** A random split would let the model learn from the future (say, 2016) and then be "tested" on the past.
  That is cheating, and the problem statement forbids it.
* **The 14-day gap at each boundary:**
  * models that predict the validation window only learn from sales up to **2015-04-17** (validation start − 14);
  * final models only learn from sales up to **2015-10-28** (test start − 14). The first test decision is made on that day, so the model may not know anything after it.
* **Evaluated test rows:** **5,909,434** (all on-shelf days of the **30,461** eligible series).
  **29 series are excluded**, because they first went on sale *inside* the test window, so they have no history.
  The official rule excludes them, and we report them.

## A5. Features: what the model looks at (38 of them)

Think of each prediction as a quiz question: "Here is what we knew 14 days ago. How much will sell on day t?"

| Group (count) | What it is | Kid version |
|---|---|---|
| Lags (6) | sales on t−14, t−21, t−28, t−35, t−42, t−364 | "How much sold on the same weekday 2, 3, 4, 5, 6 weeks ago, and one year ago?" |
| Rolling (9) | averages over 7/28/56/182 days, std, max, same-weekday mean, trend, all-history mean | "What's the usual level, and is it going up?" |
| Intermittency (3) | share of zero days, days since last sale, history length | "Does this item sell rarely? Is it new?" |
| Hierarchy (2) | same item in other stores; same store's department | "How are its 'cousins' doing?" |
| Price (3) | last full week's price, vs. its 1-year average, vs. 4 weeks earlier | "Is it on discount?" |
| Calendar (5) | weekday, day of month, month, week of year, weekend | "Is day t a Saturday? Is it December?" |
| Events (6) | religious/national/cultural/sporting event, Christmas, SNAP | "Is day t a holiday or a food-stamp day?" |
| Static (4) | store, state, category, department | "Which shop? Which aisle?" |

* All rolling windows **end at the origin**. Technically we use cumulative sums read at day t−14, so no window can contain a forbidden day.
* **Lag 7 is not allowed:** day t−7 is after the origin t−14.
* **Price** uses the last *completed* price week. The M5 price is a weekly **average** of real transactions, so the current week isn't fully known yet.
* We don't use `item_id` (3,049 meaningless codes) or `year` (trees can't extrapolate to a new year).

**Worked example (real data!)**

* Product FOODS_3_090 in store CA_3. Target **2016-01-20**, so origin **2016-01-06**.
* Normally a top seller: a year earlier (lag_364) it sold **105**.
* But it sold **0 every day from 2015-12-31 to 2016-01-06** (days_since_sale = 9). This was almost certainly out of stock.
* On 2016-01-20 it sold **55**. Our model predicted **4.43** (stock q = 5.43).
* Nothing known 14 days earlier could reveal the restock, so this is an honest miss. It is also our single hardest series in the error analysis.

## A6. How we prove there is no cheating (leakage test)

**The test:** we take the data, and for one target day we **replace every sale and price after the origin with random numbers**.
Then we rebuild the features and predict again.

**The result:** the features and the model's prediction are **bit-for-bit identical**. So the model really never looked past the origin.

**Making sure the test can actually catch a leak:** a second test changes the origin day itself. There the features *do* change.

---

# PART B — The models (you know them; here is OUR version)

All models:

* get the **same 38 features**;
* train on the **same 300,000 rows**, sampled with a fixed seed (42) from the last 730 days before the cutoff;
* are scored on the **same validation rows**;
* try a pre-declared set of settings (4–18 per model, written in `configs/full.yaml` before running), and the best one is picked on **validation** WAPE.

Forecasts are clipped at 0, because sales can't be negative.

**Why 300k and not all 41M rows?**

* RAM: 14 GB laptop.
* Time: sklearn's single-tree models and AdaBoost/GBR use one CPU core.
* Evidence it's enough: in our scaling test (25k → 3M rows), going from 300k to 3M rows improved validation WAPE by at most 0.82 points (Decision Tree), and LightGBM/XGBoost actually got **worse** (+2.2 / +1.3 points).
* Evaluation is **never** sampled: all 5.9M test rows are scored.

| Model | Kid explanation | Our chosen settings | Test WAPE |
|---|---|---|---|
| Seasonal naive (baseline) | "Same as the same weekday 2 weeks ago" (ŷ = y[t−14]) | none | 91.83% |
| Moving average (baseline) | "Average of the last 28 known days" | none | 77.53% |
| **Decision Tree** | one big flowchart of yes/no questions; each leaf = average sales | depth 12, ≥ 200 rows per leaf | 78.19% |
| **Random Forest** | 150 different trees, each on a random sample of rows and features; **average** their answers (wisdom of the crowd → less wobbly) | 150 trees, depth 18, ≥ 20 per leaf, 33% of features per split | 76.82% |
| **AdaBoost** | trees built one after another; rows that were predicted badly get **more weight** next time | 100 trees of depth 12, square loss, learning rate 0.1 | 76.98% |
| **Gradient Boosting** | each new small tree fixes the **leftover errors** (residuals) of all trees before it | 200 trees, depth 7, learning rate 0.1 | 77.16% |
| **XGBoost** | faster, regularised gradient boosting, multi-threaded | 400 trees, depth 12, **Tweedie loss** | 72.45% |
| **LightGBM** ⭐ | very fast gradient boosting that grows trees leaf by leaf, on binned features | 400 trees, 1023 leaves, **Tweedie loss** | **71.03%** (best) |
| Ridge | linear regression with a penalty (needed as the "no-PCA" comparison) | α = 1000 | 80.04% |
| **PCA + Ridge** | squash correlated features into components, then Ridge | all 23 components kept | 80.05% |
| **PCA + LightGBM** | same idea in front of LightGBM | all 23 components kept | 71.31% |

**Boosting set** as specified by the TA: AdaBoost, Gradient Boosting, XGBoost, LightGBM.

**What is Tweedie loss? (very likely question)**

* Our target is **counts with lots of zeros** (60% of days are zero) and a long tail (the 99th percentile is 17 units, the maximum is 763).
* Squared-error loss assumes a nice bell curve. Tweedie loss is designed exactly for "mostly zeros, sometimes big".
* The tuning grid offered both losses, and Tweedie won on validation for XGBoost and LightGBM.

**AdaBoost: failed in v1, fixed in v2 (very likely question!)**

* In our first run (v1) the AdaBoost grid **fixed** learning rate 0.5 and linear loss. With those settings AdaBoost.R2 over-forecast
  massively: bias **+95%**, test WAPE **131%**.
* Why: AdaBoost gives the most weight to rows with the biggest errors (rare spikes), and a high learning rate makes later trees
  chase them.
* In v2 we declared a wider grid *before running* (depth 4/8/12 × loss linear/square/exponential × learning rate 0.1/0.5). Validation
  picked depth 12, **square loss, learning rate 0.1**, and AdaBoost now scores **76.98%** on test, close to Random Forest.
  The worst v2 settings (depth 4, learning rate 0.5) still blow up to 173–301% validation WAPE, which shows the cause was the settings.
* Lesson: a bad result can be a tuning problem; we fixed it on **validation**, never on test.

**Why Random Forest < LightGBM here?**

* Averaging deep trees reduces variance, but every tree still targets the *mean* with squared error.
* Boosting with Tweedie loss models zero-heavy counts better and corrects its own mistakes step by step.

## B2. PCA (1 mark — know this well!)

**What PCA does:** it rotates many **correlated** features into new uncorrelated "summary directions" (components), sorted by how much variety (variance) they explain. Then you keep only the first k.

**Analogy:** height and arm-length are strongly related. PCA would make one "body size" direction and throw away the small leftover detail.

**Our pipeline**, fitted **only on training rows**, inside the model pipeline:

1. take the 23 numeric features (lags, rolling, intermittency, hierarchy, price);
2. log1p (squashes big numbers);
3. standardise (mean 0, std 1);
4. PCA(k);
5. Ridge or LightGBM.

**Categorical codes** (weekday, store, …) are **not** put through PCA. Rotating 0/1 category flags has no meaning, so they go next to the components: one-hot for Ridge, raw codes for LightGBM.

**Findings:**

* **PC1 alone explains 54.9%** of the variance. It is basically "how much does this item usually sell", because all the lags and averages move together.
  7 components reach 80%, and 11 reach 90%.
* **Fewer components = worse accuracy.** PCA+Ridge validation WAPE: 91.52% (3 comps) → 88.19% (8) → 85.13% (16) → **81.54% (all 23)**.
  The small leftover directions still carry useful signal (zero-share, recency, price changes).
* **With all components, PCA+Ridge equals plain Ridge** (81.54% vs 81.56%). That's expected: keeping all components is just a rotation, and Ridge's penalty doesn't care about rotations.
* **For LightGBM, PCA hurts a little:** test 71.31% vs 71.03%. Trees split one feature at a time, and mixing features into components blurs individually useful features.
* **Conclusion:** PCA is correctly implemented and fairly compared (same regressor with and without it). Dimensionality reduction doesn't pay off here, because 38 features is already small.

## B3. Metrics

**WAPE (primary metric)**

* Formula: WAPE = Σ|y − ŷ| / Σy, pooled over **all** test rows, shown as a percentage. Lower is better.
* Example: actual y = [0, 2, 4, 4] and forecast ŷ = [1, 1, 4, 6] → errors 1+1+0+2 = 4, total sales 10, so **WAPE = 40%**.
* **Why not MAPE?** MAPE divides by each y, which is 0 on 60% of days, so it's undefined. WAPE divides by *total* sales.
* If total sales were 0, we return "undefined" (NaN). We don't fake it with a tiny epsilon.

**NSC: Normalised Stocking Cost (decision metric, official)**

* Formula: NSC = ( 2 · Σ max(y − q, 0)  +  1 · Σ max(q − y, 0) ) / Σ y
* Example: 10 sold, we stocked 7 → 3 short × 2 = 6 → NSC = 6/10 = **0.6**.
* **If instead we stocked 13** → 3 left over × 1 = 3 → NSC = **0.3**. Being short is punished twice as hard.
* With costs 1 and 1 and q = ŷ, NSC equals WAPE. We use that as a check in our tests.

**Supporting metric (allowed by the TA): WRMSSE**

* This is the official M5 competition metric. It checks how well forecasts **add up** at 12 levels (total, state, store, …, item).
* It ranks models very differently from WAPE: Gradient Boosting is best on test WRMSSE (0.816), Random Forest 0.833, while LightGBM
  scores 1.416, worse than the naive baselines (1.155). The reason: LightGBM under-forecasts total sales by 23%, which is cheap item by
  item but adds up at store and state level. WAPE is our official primary metric, so LightGBM stays selected; we report this honestly.

## B4. From forecast to stock decision

* **Baseline (always reported, as required):** q = ŷ. We check in code and tests that it is *exactly* equal.
* **Our policy:** q = max(0, ŷ + k · σ₂₈), where σ₂₈ = how much the item's sales jump around (std of the last 28 known days).
* **Why add safety stock?** A shortage costs 2 and a leftover costs 1. So it is smart to stock a bit **more** than the average guess (the "newsvendor" idea).
  The best stock level is the demand level you'll cover 2 out of 3 times (2/(2+1)), which is above the average.
* **How k is chosen:** k is picked on **validation** (LightGBM: k = 0.4) and then frozen.
* **Result for LightGBM on test:**
  * NSC **1.180 → 1.130**
  * fill rate (share of demand covered) **53.02% → 66.79%**
* **Bias trade-off:** with q = ŷ, Random Forest has a lower NSC (1.159) than LightGBM (1.180), because LightGBM under-forecasts
  and shortages cost double. With the safety-stock policy, LightGBM is best again (1.130 vs 1.146).
* **Sensitivity check:** if shortages cost more, validation picks a bigger k: cost ratio 1 → k = 0; 2 → 0.4; 4 → 1.0; 9 → 1.5. That's exactly the logical pattern.

---

# PART C — Results and the three analyses

## C1. Final test results (latest 10%, frozen choices)

| Model | Validation WAPE | **Test WAPE** | NSC (q = ŷ) | NSC (q = ŷ + kσ) |
|---|---|---|---|---|
| **LightGBM** ⭐ | 71.82% | **71.03%** | 1.180 | **1.130** |
| PCA + LightGBM | 71.86% | 71.31% | 1.211 | 1.139 |
| XGBoost | 74.20% | 72.45% | 1.221 | 1.155 |
| Random Forest | 77.13% | 76.82% | **1.159** | 1.146 |
| AdaBoost | 77.52% | 76.98% | 1.170 | 1.155 |
| Gradient Boosting | 77.67% | 77.16% | 1.171 | 1.155 |
| Moving average | 78.40% | 77.53% | 1.172 | 1.166 |
| Decision Tree | 78.94% | 78.19% | 1.185 | 1.169 |
| Ridge / PCA + Ridge | 81.56% / 81.54% | 80.04% / 80.05% | 1.229 | 1.221 |
| Seasonal naive | 91.32% | 91.83% | 1.383 | 1.378 |

**Key messages:**

* LightGBM was chosen on **validation**, and the ranking held on **test**.
* It beats the best simple baseline by **6.5 points** of WAPE.
* **"71% WAPE sounds bad?"** At single product-store-day level, demand is tiny and random: the median day sells **0** units and 75% of days sell ≤ 1.
  Much of that error is pure luck (who walks in that day) and can't be predicted 14 days ahead. Totals are much more predictable than single shelves.

## C2. Analysis A: feature ablation ("remove one group, what breaks?")

**Experiment:**

* Retrain every model with one feature group removed (8 groups) and with "lags + rolling only".
* 100k training rows; scored on all validation days of 10,000 seeded series; 90 runs.
* Δ = WAPE(without group) − WAPE(all features). A positive Δ means the group **helped**.

**Findings** (median Δ across all 9 ML models):

* **Rolling statistics matter most**, for every model: +1.89 points (Ridge +7.56).
* **Calendar is second** for most models (median +0.12; Random Forest +0.58, PCA+LightGBM +0.44): strong weekend effect.
* **Lags add little once rolling averages exist** (+0.20). They're *redundant* with rolling, not useless.
* **Intermittency** is essential for linear models (Ridge +6.00) but not for trees, which can work it out themselves (for LightGBM/XGBoost removing it even helped by ~1.2 points in this single run).
* Hierarchy, price, events and static: at most ±0.52 points each, i.e. within noise. We don't claim they matter.
* **Lags + rolling only** loses +0.71 points (median), so the other groups together are still useful.

## C3. Analysis C: efficiency ("is the extra cost worth it?")

Hardware: Intel i5-12450H (12 threads), 14 GB RAM, no GPU. Inference was timed 5 times on 200,000 fixed rows, and we report the median. Each scaling fit ran in a fresh process so its peak memory could be measured.

| Model | Final fit | Predict 100k rows | Size on disk |
|---|---|---|---|
| LightGBM | 51 s | 2.34 s | 42 MB |
| XGBoost | 21 s | 0.45 s | 30 MB |
| Random Forest | 40 s | 0.41 s | **67 MB** |
| AdaBoost | 600 s | 1.30 s | 4.7 MB |
| Gradient Boosting (sklearn) | **681 s** | 0.38 s | 0.5 MB |
| Decision Tree | 5.4 s | 0.01 s | 0.05 MB |
| Ridge | 0.9 s | 0.11 s | ~0 MB |

**Findings:**

* **The best model is also cheap:** LightGBM trains in under a minute with multi-threaded histogram tricks (v2 uses big trees, 1023 leaves).
* sklearn's Gradient Boosting (681 s) and AdaBoost (600 s) are **12–13× slower** than LightGBM *and* less accurate, because they are single-threaded.
* Random Forest is the biggest file (150 deep trees).
* **Tuning time vs final fit time** are reported separately: e.g. tuning AdaBoost's 18 settings took 3,659 s in total.
* **Training size (25k → 3M rows):** more data barely helps. From 300k to 3M rows: Decision Tree −0.82, Gradient Boosting −0.34, Random Forest
  −0.11 points; LightGBM **+2.21** and XGBoost **+1.34** (worse, probably because their settings were tuned for 300k rows).
  AdaBoost at 3M rows took 69 minutes to fit. Ridge at 3M was **skipped** (projected memory over the laptop budget), and we recorded that.

## C4. Analysis E: error analysis ("where and why does it fail?")

**Which direction (LightGBM, test):**

* It **over**-predicts on **66.6%** of rows: small positive guesses on the many zero days.
* But **66.2%** of the total error *volume* comes from **under**-prediction: a few big misses on busy days (overall bias −22.9%).

**Zero days and spikes:**

* **Zero-demand days** carry 22.3% of the error. WAPE alone is undefined on them (total = 0), so we used "share of error" instead.
* **Spike days** (sales > average + 3·std): **99.9%** of their error is under-prediction. Spikes can't be seen 14 days ahead.

**By group:**

| Group | WAPE |
|---|---|
| Demand level, quietest 20% of products | 109% |
| Demand level, busiest 20% | 58% |
| FOODS | 66.4% |
| HOUSEHOLD | 75.5% |
| HOBBIES | 91.2% |
| Store CA_3 (best) | 65.1% |
| Store CA_4 (worst) | 83.0% |
| Weekends (busier days) | lowest, ~67–68% |

* Demand level is the strongest pattern: rare items are noisy relative to their small volume.
* New items (no history at the origin) are among the hardest: 109%.

**Christmas 2015** (stores closed): only **14 units** sold across 30,461 series.

| Model | Total units forecast |
|---|---|
| XGBoost | 6 |
| LightGBM | 246 |
| Gradient Boosting | 21,153 |
| Random Forest | 33,545 |
| Moving average | 36,714 |

The Tweedie boosters learned the "Christmas" calendar flag from just 2 Christmases in training; Gradient Boosting only partly, the other trees not at all.

**Shared errors:** the models' errors are highly correlated (median correlation **0.90**). They all fail on the *same* rows (spikes, launches, stock-outs).
Choosing a different model mostly changes the overall bias (Tweedie boosters −23 to −28%, sklearn trees −1 to −3%), not *which* rows are hard.

**Honesty point:** these are associations, not proven causes. For example, we suspect stock-outs recorded as zero sales, but the data has no stock-out column to prove it.

---

# PART D — Viva questions with answers

*(Short answers first. Say the number if you know it.)*

## D1. Problem and data

1. **What is the problem?** For every product-store and test day t, forecast units sold (ŷ) and decide units to stock (q), using only information available at the end of t−14.
2. **Regression or classification?** Regression: predicting a count of units sold.
3. **What does one row / one training example represent?** One (product, store, target day t). The inputs are features computed at origin t−14; the label is the units sold on day t.
4. **How big is the dataset?** 30,490 series × 1,941 days = 59.2M cells; 46.9M valid observations; 12.3M missing (not yet listed).
5. **What is the target variable?** Daily units sold per product-store.
6. **How did you handle missing values?** Days before an item's first price week are "not listed": we keep them as missing (NaN), never as zero. Feature windows that fall before launch use a fixed fallback (the series' mean so far, or 0 with no history). Nothing is learned from the test set.
7. **Any duplicates or bad values?** We checked: unique series ids, unique (item, store), consecutive day columns matching the calendar, no negative or non-integer sales, unique price keys. All passed.
8. **What did EDA show?**
   * 59.8% of valid days have zero sales; the median day sells 0 units and the 99th percentile is 17.
   * Strong weekend peak; Christmas ≈ 0 (stores closed).
   * SNAP days raise FOODS sales by 11% (CA), 17% (TX) and 30% (WI).
   * Most series are "intermittent" (22,218 of 30,490).
9. **Did EDA look at test data?** No. EDA used development data only (before 2015-11-11), so test patterns couldn't influence our design.
10. **Which dataset? Why only one?** M5 daily. The problem statement allows one; it is large (59M cells) and has all the needed columns (sales, calendar, price).

## D2. Protocol and leakage

11. **What is the 14-day rule?** A prediction for day t can only use information available at the end of day t−14.
12. **Does it mean forecasting the next 14 days' total?** No. Each single day is forecast exactly 14 days ahead.
13. **How did you split?** By time. Test = latest 10% = 194 days (2015-11-11 → 2016-05-22); validation = the 194 days before; the rest is training.
14. **How did you calculate n_test?** round(0.10 × 1941) = round(194.1) = 194.
15. **Why not a random split?** It would train on future days and test on past days, which leaks the future. The problem statement forbids it.
16. **Why can't you use lag 7?** Day t−7 is after the origin t−14, so it is unknown when the decision is made.
17. **How do rolling means avoid leakage?** Every window ends at t−14. We compute them from cumulative sums read at the origin, so later days can't enter.
18. **How do you *prove* no leakage?** A unit test replaces all sales and prices after the origin with random values: features and predictions stay bit-identical. A second test confirms that changing the origin day *does* change them.
19. **Your test-period sales are used as lag inputs later in the test window. Isn't that leakage?** No. On 2016-03-01 a real shop knows sales up to 2016-02-16. Using them as *inputs* is realistic. They are never used to train, tune or choose anything.
20. **What data were the final models trained on?** Development targets up to 2015-10-28 (test start − 14), sampled to 300k rows. That's a conservative reading of "you may refit on development data".
21. **Was the test set used for tuning?** No. All choices (model, settings, k) were frozen on validation first. Our code refuses to run the final test without the frozen specification.
22. **Why were 29 series excluded?** They have no sales history before the test window (they launch inside it). The official rule evaluates only series with at least one valid development observation.
23. **Is price known 14 days ahead?** We don't assume it. M5 price is a weekly *average* of real sales, so we only use the last *completed* week at the origin.
24. **Which columns are static, known-in-advance or outcome-like?**
    * Static: store, state, category, department.
    * Known in advance: calendar, events, SNAP.
    * Outcome-like: sales (and price, treated conservatively).
    * See the column audit table in the report.

## D3. Models

25. **Which models did you implement?**
    * Decision Tree, Random Forest
    * AdaBoost, Gradient Boosting, XGBoost, LightGBM
    * PCA + Ridge and PCA + LightGBM (with Ridge as the no-PCA comparison)
    * two baselines
26. **Which model is best and why?** LightGBM (test WAPE 71.03%). Boosting corrects its own errors step by step, Tweedie loss fits zero-heavy counts, and it can use many leaves (1023) fast. Its weakness: it under-forecasts totals (bias −23%).
27. **How did you choose hyperparameters?** A grid (4–18 settings per model) declared in the config file before running. We picked the lowest *validation* WAPE. Note: LightGBM's best value (1023 leaves) is at the edge of its grid; we report that rather than widening it again.
28. **Difference between bagging (Random Forest) and boosting?**
    * Bagging: many independent trees on random samples, averaged → lowers variance.
    * Boosting: trees built in sequence, each fixing the previous errors → lowers bias.
29. **Difference between AdaBoost and Gradient Boosting?**
    * AdaBoost re-weights the *rows* that were wrong.
    * Gradient Boosting fits each new tree to the *residuals* (the gradient of the loss).
30. **Why did AdaBoost fail in your first run?** The v1 grid fixed learning rate 0.5 and linear loss; up-weighting the largest errors that aggressively chases rare spikes → +95% bias, 131% WAPE. In v2 (wider grid declared before running) validation chose square loss, learning rate 0.1, depth 12 → 76.98% test WAPE. So it was a tuning problem, fixed using validation only.
31. **XGBoost vs LightGBM?** Both are gradient boosting. XGBoost grows trees level by level (depth 12 here); LightGBM grows leaf by leaf (up to 1023 leaves) with histogram binning. Both are multi-threaded and support Tweedie loss.
32. **What is Tweedie loss?** A loss function for non-negative data with many zeros and a long tail, like our sales. It beat squared error on validation for XGBoost and LightGBM.
33. **Why train on 300k rows, not 41M?** Memory (14 GB laptop) and time (single-core sklearn models). All models get the same rows (fair). Scaling tests up to 3M rows showed at most 0.82 points gain, and LightGBM got worse. Evaluation used all rows.
34. **How do you make the comparison fair?** Same features, same training rows, same validation rows, similar tuning budgets, same seed, same clipping at 0.
35. **Is the result reproducible?** Yes. Seed 42 everywhere. We re-ran all 12 stages of v1 from scratch and got **identical** numbers to 5 decimals.
36. **What are your baselines and why?** Seasonal naive y[t−14] (same weekday, the smallest allowed lag) and a 28-day moving average. A model must beat these to be worth it. Several models (Decision Tree, Ridge) don't beat the moving average!

## D4. PCA

37. **What is PCA?** A method that rotates correlated features into uncorrelated components ordered by explained variance, so you can keep fewer dimensions.
38. **Is PCA a model?** No, it's preprocessing. We benchmarked it as "PCA + regressor" against "the same regressor without PCA".
39. **Why scale before PCA?** PCA follows variance, so features with big numbers would dominate. We use log1p then standardisation.
40. **Where is PCA fitted?** Only on training rows, inside the pipeline, so there's no leakage.
41. **How did you choose the number of components?** We tried k ∈ {3, 5, 8, 12, 16, 20, all} on validation. Using all components was best.
42. **How much variance does PC1 explain?** 54.9%. 7 components reach 80%, 11 reach 90%.
43. **Why didn't PCA help?** The small components still contain useful signal, 38 features is already few, and trees prefer the original features.
44. **Why is PCA+Ridge with all components equal to Ridge?** Keeping all components is a pure rotation, and Ridge's penalty is rotation-invariant, so the predictions are the same.
45. **What about categorical features in PCA?** Not included: one-hot or code features are passed alongside the components, because rotating category flags is meaningless.

## D5. Metrics and stock policy

46. **Formula of WAPE?** Σ|y − ŷ| / Σy over all evaluated rows. Lower is better.
47. **Why WAPE and not MAPE or RMSE?** MAPE breaks on zero sales (60% of days). WAPE is scale-free and robust. RMSE is reported as supporting evidence.
48. **Formula of NSC?** (2·Σ max(y − q, 0) + 1·Σ max(q − y, 0)) / Σy.
49. **Why is q not equal to ŷ?** ŷ is a guess of demand. q is a decision that also considers costs: running out costs double, so we stock a bit extra.
50. **How did you choose k?** On validation, by minimising NSC. LightGBM: k = 0.4. Then frozen.
51. **Did the policy help?** Yes, for every model. LightGBM: NSC 1.180 → 1.130; fill rate 53% → 67%. It helps most for the under-forecasting boosters.
52. **Why is q = ŷ still reported?** The problem statement requires it, so models can be compared fairly.
53. **What is the fill rate?** The share of real demand the stock would cover: Σ min(y, q) / Σy.
54. **What if costs were different?** The sensitivity table shows k grows with the shortage cost: ratio 1 → 0, 2 → 0.4, 4 → 1.0, 9 → 1.5.

## D6. Analyses

55. **Which three analyses did you choose?** A (feature ablation), C (efficiency) and E (error analysis).
56. **Most important feature group?** Rolling statistics: removing them costs about +1.9 points of WAPE (median), and +7.6 for Ridge.
57. **Why do lags look unimportant?** They overlap with rolling averages (redundant). Remove both and the loss is large.
58. **Which model is most efficient?** LightGBM and XGBoost: best accuracy and under a minute to train. sklearn Gradient Boosting and AdaBoost are ~12× slower (single-threaded) and worse.
59. **Where does the model make most errors?** Rare/slow items (109% WAPE for the quietest 20%), HOBBIES, new items, spike days (almost always under-predicted), and Christmas for some models.
60. **Do different models make different mistakes?** Mostly the same (median error correlation 0.90). Model choice changes the bias more than which rows are hard.
61. **Is error analysis on test allowed?** Yes, as a *description only*: no tuning was done after it. Decisions were made with the validation version.

## D7. UI and engineering

62. **What does the UI do?** A Streamlit app with 7 pages:
    * overview
    * product-store explorer (history, forecasts, stock)
    * live inference with the frozen model
    * model comparison
    * analyses A/C/E
    * data & EDA with the column audit
    * CSV export
63. **Does the UI train models?** No. It only reads saved models and results.
64. **How does the UI avoid cheating?** It labels test dates as "historical backtest" and dates after 2016-05-22 as "genuine future forecast". It refuses dates inside the training period.
65. **How do you know UI predictions are correct?** A test checks that live inference gives exactly the same numbers as the saved batch predictions.
66. **How many tests?** 30. They cover leakage, lags, split boundaries, metrics (including zero denominator), q = ŷ, coverage, model save/load, WRMSSE and every UI page.
67. **Any problems during the project?**
    * The first full run crashed from too much memory (two heavy jobs at once). We fixed it with streaming features, chunked prediction and a 5 GB cap.
    * After the TA's instructions, we removed two extra boosting models. The selected model didn't change.
    * In v2, one 3M-row scaling fit was killed by our 5 GB memory cap (the parent process still held the data). We fixed the code and re-ran only that point.

## D8. Tricky / "trap" questions

68. **"Your WAPE is 71%, isn't that terrible?"** At product-store-day level, demand is tiny and random (median 0 units), so a lot of error is unavoidable 14 days ahead. What matters is beating the baselines (77.5%, 91.8%) and good stock decisions. Busy items reach 58%.
69. **"Did you look at the test set and then change something?"** Be honest: the test window was scored in **three runs**:
    v1, an exact reproduction of v1 (identical numbers), and v2. Between v1 and v2 we widened the hyperparameter grids, mainly because
    AdaBoost had failed. That failure was visible on **validation** too (123.8%). The new grids were written down before v2 ran, every choice
    inside v2 was made on validation only, and we kept v2 as the official run even though it is slightly *worse* on NSC
    (1.124 → 1.130). All of this is disclosed in report §10, with a v1 vs v2 table.
70. **"Why not use more data / deep learning / the Kaggle winner's tricks?"** We followed the problem statement and the evaluation scheme (the required models). More rows barely helped in our scaling test.
71. **"How is this different from the Kaggle M5 competition?"** Kaggle forecasts 28 days from one start date and uses WRMSSE. Our task forecasts each day 14 days ahead with WAPE/NSC and a different test window. (As a side check we once submitted the same model to Kaggle: private score 0.69985; this is not part of the project.)
72. **"If LightGBM is best on WAPE, why is it so bad on WRMSSE (1.416)?"** It under-forecasts total sales by 23% on test. Per item that is
    cheap in WAPE (WAPE rewards median-like forecasts, and the median of zero-heavy sales is low), but the shortfalls add up at store and state
    level, which WRMSSE punishes. The nearly unbiased Gradient Boosting (0.816) and Random Forest (0.833) win there. WAPE is our official
    metric, so LightGBM stays selected; if totals mattered, we would add a bias correction chosen on validation.
73. **"What would you improve with more time?"** Train on more rows per store (separate models per store), add a bias correction chosen on validation, use quantile models for q, and add promotion or stock-out data if available.
74. **"What is the worked example?"** FOODS_3_090 at CA_3: 0 sales for 9 days (likely out of stock), then 55. We predicted 4.4. It shows the honest limit of the 14-day rule.

---

# PART E — Numbers cheat-sheet (memorise!)

| Thing | Number |
|---|---|
| Series (product × store) | **30,490** (3,049 items × 10 stores) |
| Days | **1,941** (2011-01-29 → 2016-05-22) |
| Daily cells / valid / missing | 59.18M / **46.88M** / 12.30M |
| n_test | **194 days = round(0.10 × 1941)** |
| Test window | **2015-11-11 → 2016-05-22** |
| Validation window | 2015-05-01 → 2015-11-10 |
| Final training cutoff | 2015-10-28 (test start − 14) |
| Evaluated test rows / series | **5,909,434** / 30,461 (29 excluded) |
| Features | **38** (23 numeric for PCA; Ridge sees 155 after one-hot) |
| Training rows per model | 300,000 (seed 42, last 730 days) |
| Best model | **LightGBM**, test WAPE **71.03%** (validation 71.82%) |
| Best baseline | Moving average, 77.53% |
| LightGBM NSC | 1.180 (q = ŷ) → **1.130** (k = 0.4) |
| LightGBM bias | −22.9% (under-forecasts totals) |
| Runs | v1 → exact reproduction → **v2 (official, wider grids)** |
| Zero-sales days | 59.8% |
| PC1 explained variance | 54.9% (7 comps → 80%) |
| Most important feature group | Rolling statistics |
| Tests | 30, all passing |
| UI | Streamlit, 7 pages, never trains |

---

# PART F — Who explains what (suggestion)

Everyone must be able to answer **every** part (the viva is individual!), but each person can "own" one area:

| Person | Own area | Must master |
|---|---|---|
| Member 1 | Problem, data, EDA, missing vs zero, column audit | Parts A1–A3, D1 |
| Member 2 | 14-day rule, split, features, leakage test | Parts A2, A4–A6, D2 |
| Member 3 | Models, boosting, PCA, metrics, stock policy | Parts B, D3–D5 |
| Member 4 | Analyses A/C/E, UI demo, engineering | Part C, D6–D7 |

**Before the viva:**

- [ ] Each person can tell the 1-minute story (Part A1–A2) from memory.
- [ ] Each person can write the WAPE and NSC formulas and compute the small examples.
- [ ] Each person can explain why we split by time and how the leakage test works.
- [ ] Practise the UI demo once: Overview → Explorer (FOODS_3_090 at CA_3) → Live inference (2016-06-05 future, 2016-01-20 backtest, 2014-01-01 rejected).
- [ ] Know the "trap" answers in D8.

**The 60-second pitch:**
> "We built a system that decides how many units of each of 30,490 Walmart products to stock in each store every day, using only
> information available 14 days earlier. We split the data by time: the latest 10%, 194 days, is the test set, used only for final scoring.
> We built 38 leakage-safe features and proved with a test that no future data is used. We compared Decision Tree, Random Forest,
> four boosting methods and PCA pipelines on the same data. LightGBM was best, with 71% WAPE versus 77.5% for the best simple
> baseline. A safety-stock rule chosen on validation then lowered the official stocking cost from 1.180 to 1.130. We also did
> feature ablation, efficiency and error analyses, and built a Streamlit app that shows forecasts, stock decisions and all results."
