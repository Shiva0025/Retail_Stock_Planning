"""Column availability audit (required by the problem statement §5).

Type is one of: static | known-in-advance | outcome-like | identifier | not used.
"Availability at origin" states what can be used for target day t when the decision is made at
the end of t-14.
"""
from __future__ import annotations

import pandas as pd

RAW = [
    # column, file, meaning, type, availability, transformation, justification
    ("id", "sales", "series key = item_store", "identifier", "yes", "row key only",
     "Identifies the series; not a model input."),
    ("item_id", "sales", "product identifier (3,049 levels)", "static", "yes",
     "not used as a raw feature", "Identity is captured by the series' own lag/rolling features; 3,049-level codes would be arbitrary for trees."),
    ("dept_id", "sales", "department (7)", "static", "yes", "integer code (trees) / one-hot (linear, PCA pipelines)",
     "Fixed product catalogue attribute."),
    ("cat_id", "sales", "category: FOODS, HOBBIES, HOUSEHOLD", "static", "yes", "code / one-hot",
     "Fixed product catalogue attribute."),
    ("store_id", "sales", "store (10)", "static", "yes", "code / one-hot", "Location identity never changes."),
    ("state_id", "sales", "state: CA, TX, WI", "static", "yes", "code / one-hot; selects the SNAP column",
     "Location attribute."),
    ("d_1 … d_1941", "sales", "units sold per day (TARGET)", "outcome-like", "only days <= t-14",
     "lags 14,21,28,35,42,364; rolling stats on windows ending at t-14; expanding mean; zero share; days since sale",
     "The target itself; anything on t-13..t is forbidden."),
    ("date / d", "calendar", "calendar date and day index", "known-in-advance", "yes",
     "day of week, day of month, month, ISO week, weekend flag", "Calendar of a future day is known."),
    ("wm_yr_wk", "calendar", "retail week id", "known-in-advance", "yes",
     "used only to map weekly prices to days", "Calendar structure."),
    ("weekday / wday", "calendar", "weekday name / number", "known-in-advance", "yes",
     "replaced by our own dow (0=Mon)", "Redundant with date."),
    ("month / year", "calendar", "month, year", "known-in-advance", "yes",
     "month used; year NOT used", "Year would ask trees to extrapolate to unseen values; trend is carried by recent lags."),
    ("event_name_1/2", "calendar", "holiday / event name", "known-in-advance", "yes",
     "Christmas flag (stores closed) from the name", "Holidays and events are scheduled in advance."),
    ("event_type_1/2", "calendar", "event type", "known-in-advance", "yes",
     "4 binary flags for day t: Religious, National, Cultural, Sporting", "Published event calendar."),
    ("snap_CA/TX/WI", "calendar", "SNAP food-stamp purchase allowed", "known-in-advance", "yes",
     "flag for the store's state on day t", "SNAP dates are published in advance by each state."),
    ("sell_price", "prices", "weekly average price of item in store", "outcome-like (treated conservatively)",
     "only completed price weeks <= t-14",
     "price of the last completed week at origin; ratio to its 52-week mean; ratio to 4 weeks earlier",
     "A weekly AVERAGE transaction price is partly realised during the week and planned prices are not "
     "documented, so the statement's 'planned price' allowance is not assumed."),
    ("sales_train_validation.csv", "file", "Kaggle subset (d_1..d_1913)", "not used", "-", "-",
     "Strict subset of sales_train_evaluation.csv."),
    ("sample_submission.csv", "file", "Kaggle submission template", "not used", "-", "-",
     "Not data; belongs to the Kaggle protocol, which we do not follow."),
]

ENGINEERED = [
    ("lag_14 … lag_42", "lags", "units on t-14, t-21, t-28, t-35, t-42 (same weekday as t)", "outcome-like, lagged >= 14 days"),
    ("lag_364", "lags", "units on t-364 (same weekday, one year earlier)", "outcome-like, lagged 364 days"),
    ("rmean_7/28/56/182", "rolling", "mean of listed days in the window ending at t-14", "outcome-like, window ends at origin"),
    ("rstd_28, rmax_28", "rolling", "std / max over the 28 days ending t-14", "outcome-like"),
    ("dow_mean_4", "rolling", "mean of lag_14, lag_21, lag_28, lag_35", "outcome-like"),
    ("trend_7_56", "rolling", "(rmean_7+1)/(rmean_56+1)", "outcome-like"),
    ("exp_mean", "rolling", "mean of all listed days up to t-14", "outcome-like"),
    ("zero_frac_28", "intermittency", "share of zero days in the 28 days ending t-14", "outcome-like"),
    ("days_since_sale", "intermittency", "days from last positive sale to t-14", "outcome-like"),
    ("hist_len", "intermittency", "number of listed days up to t-14", "derived from listing dates up to origin"),
    ("item_rmean_28", "hierarchy", "mean rmean_28 of the same item across stores", "outcome-like (other series), at origin"),
    ("store_dept_rmean_28", "hierarchy", "mean rmean_28 over the store's department", "outcome-like (other series), at origin"),
    ("price_origin, price_rel_364, price_chg_28", "price", "completed-week price features", "price known at origin"),
    ("dow, dom, month, weekofyear, is_weekend", "calendar", "properties of day t", "known-in-advance"),
    ("ev_* (4), is_christmas, snap", "events", "event / SNAP flags of day t", "known-in-advance"),
    ("store/state/cat/dept codes", "static", "catalogue attributes", "static"),
]


def audit_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame(RAW, columns=["column", "source", "meaning", "type", "available_for_day_t",
                                     "transformation_or_lag", "justification"])
    eng = pd.DataFrame(ENGINEERED, columns=["feature", "group", "definition", "availability"])
    return raw, eng
