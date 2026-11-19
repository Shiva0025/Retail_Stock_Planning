"""Retail Stock Planning — interactive UI.

Reads ONLY saved artifacts produced by the pipeline (`python -m rsp.cli ...`); it never trains.
Run:  streamlit run app/streamlit_app.py            (full run artifacts)
      RSP_CONFIG=configs/smoke.yaml streamlit run app/streamlit_app.py   (smoke artifacts)
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsp import models as M  # noqa: E402
from rsp.config import load_config, load_json  # noqa: E402

st.set_page_config(page_title="Retail Stock Planning", page_icon="📦", layout="wide")

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9890"


# ----------------------------------------------------------------------------------------
# Loading (cached; nothing here trains)
# ----------------------------------------------------------------------------------------
@st.cache_resource
def get_cfg():
    path = os.environ.get("RSP_CONFIG", "configs/full.yaml")
    cfg = load_config(path)
    return cfg


@st.cache_resource
def get_data(_cfg):
    from rsp.data import load_data
    return load_data(_cfg, mmap=True)


@st.cache_resource
def get_forecaster(_cfg):
    from rsp.forecast import Forecaster
    return Forecaster(_cfg)


@st.cache_data
def read_csv(path: str):
    return pd.read_csv(path)


@st.cache_resource
def wide(_cfg, model: str, kind: str):
    p = _cfg.preds_out / "test_wide" / f"{model}_{kind}.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


@st.cache_data
def future_frame(_cfg_name: str, model: str, series_id: str):
    cfg = get_cfg()
    p = cfg.preds_out / "future" / f"{model}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p, filters=[("series_id", "==", series_id)])


cfg = get_cfg()
missing = [p for p in [cfg.data_out / "Y.npy", cfg.results / "frozen_spec.json", cfg.results / "final" / "test_metrics.csv"]
           if not p.exists()]
st.sidebar.title("📦 Retail Stock Planning")
st.sidebar.caption(f"Artifacts: **{cfg.run_name}** run (`{Path(cfg.config_path).name}`)")
if cfg.run_name != "full":
    st.sidebar.warning("SMOKE-TEST artifacts: tiny subset, NOT project results.")
if missing:
    st.error("Required pipeline artifacts are missing — run the pipeline first:\n\n" +
             "\n".join(f"- `{p.relative_to(ROOT)}`" for p in missing) +
             f"\n\n`scripts/run_capped.sh {Path(cfg.config_path).relative_to(ROOT)} prepare tune freeze final`")
    st.stop()

data = get_data(cfg)
spec = load_json(cfg.results / "frozen_spec.json")
sp = data.split
H = int(spec["horizon"])
test_metrics = read_csv(str(cfg.results / "final" / "test_metrics.csv"))
val_summary = read_csv(str(cfg.results / "validation" / "validation_summary.csv"))
MODELS = M.BASELINES + M.ML_MODELS
avail = [m for m in MODELS if wide(cfg, m, "yhat") is not None]

PAGES = ["Overview", "Forecast & stock explorer", "Live inference", "Model comparison", "Analyses (A · C · E)",
         "Data & EDA", "Export"]
_qp = st.query_params.get("page")          # deep links, e.g. ?page=2 (used for demo links and screenshots)
_default = int(_qp) if _qp is not None and str(_qp).isdigit() and int(_qp) < len(PAGES) else 0
page = st.sidebar.radio("Page", PAGES, index=_default)
st.sidebar.divider()
st.sidebar.markdown(f"**Preferred model (validation):** {M.DISPLAY[spec['preferred_model']]}  \n"
                    f"**Test window:** {sp['test']['start_date']} → {sp['test']['end_date']} ({sp['n_test']} days)  \n"
                    f"**Rule:** forecast for day t uses data up to end of t−{H}")


def fig(name):
    p = cfg.figures / name
    if p.exists():
        st.image(str(p), use_container_width=True)
    else:
        st.info(f"figure `{name}` not produced yet")


def table(path, **kw):
    p = Path(path)
    if p.exists():
        st.dataframe(read_csv(str(p)), use_container_width=True, hide_index=True, **kw)
    else:
        st.info(f"`{p.relative_to(ROOT)}` not produced yet")


# ----------------------------------------------------------------------------------------
if page == "Overview":
    st.title("How many should we stock?")
    st.markdown(
        "For every product × store and every day **t**, the system outputs a **forecast ŷ** (units expected to sell) "
        f"and a **stock quantity q**, using only information available at the **end of day t−{H}** (the 14-day rule).")
    c = st.columns(4)
    c[0].metric("Series (item × store)", f"{data.S:,}")
    c[1].metric("Days in timeline (D)", f"{sp['D']:,}")
    c[2].metric("Test days n_test = round(0.1·D)", sp["n_test"])
    c[3].metric("Evaluated test rows", f"{sp['test_eligible_rows']:,}")
    st.subheader("Chronological split")
    st.dataframe(pd.DataFrame([
        {"part": "Training (validation models)", "dates": f"{sp['first_date']} → {sp['validation']['fit_target_cutoff_date']}",
         "role": "training targets for model selection"},
        {"part": "Validation", "dates": f"{sp['validation']['start_date']} → {sp['validation']['end_date']}",
         "role": "tuning, policy selection, analyses"},
        {"part": "Final refit", "dates": f"{sp['first_date']} → {sp['test']['fit_target_cutoff_date']}",
         "role": "training targets for the frozen final models (≤ T−14)"},
        {"part": "Test (used once)", "dates": f"{sp['test']['start_date']} → {sp['test']['end_date']}",
         "role": "historical backtest — final numbers only"},
        {"part": "Future", "dates": f"{sp['future']['start_date']} → {sp['future']['end_date']}",
         "role": "genuine forecasts (no actuals exist)"}]), hide_index=True, use_container_width=True)
    st.caption(f"Excluded from test evaluation: {sp['test_excluded_series']} series with no listed day before "
               f"{sp['test']['start_date']} (they launch inside the test window).")
    st.subheader("Headline results (final test window, frozen choices)")
    show = test_metrics[["display", "wape", "nsc_baseline", "nsc_policy", "k_policy"]].copy()
    show["wape"] = (show["wape"] * 100).round(2)
    st.dataframe(show.rename(columns={"display": "model", "wape": "WAPE %", "nsc_baseline": "NSC (q=ŷ)",
                                      "nsc_policy": "NSC (q=ŷ+kσ)", "k_policy": "k"}),
                 hide_index=True, use_container_width=True)
    st.info("**Metrics.** WAPE = Σ|y−ŷ| / Σy (primary). NSC = (c_u·Σmax(y−q,0) + c_o·Σmax(q−y,0)) / Σy with "
            "c_u = %s per unit short and c_o = %s per unit left over (official course definition). Lower is better for both. "
            "Boosting models as specified by the TA: AdaBoost, Gradient Boosting, XGBoost, LightGBM."
            % (spec["policy"]["cost"]["c_u"], spec["policy"]["cost"]["c_o"]))

# ----------------------------------------------------------------------------------------
elif page == "Forecast & stock explorer":
    st.title("Forecast & stock explorer")
    st.caption("Shows SAVED predictions from the frozen final models. Test-window values are **historical backtests**; "
               "values after the last data date are **genuine future forecasts**.")
    meta = data.meta
    c = st.columns([1, 1, 2, 1.4])
    store = c[0].selectbox("Store", sorted(meta["store_id"].unique()))
    dept = c[1].selectbox("Department", sorted(meta["dept_id"].unique()))
    items = meta[(meta["store_id"] == store) & (meta["dept_id"] == dept)]
    item = c[2].selectbox("Product", items["item_id"].tolist())
    model = c[3].selectbox("Model", avail, index=avail.index(spec["preferred_model"]), format_func=M.DISPLAY.get)
    row = items[items["item_id"] == item].iloc[0]
    s, sid = int(row["series_idx"]), row["id"]
    hist_days = st.slider("History shown before the test window (days)", 28, 730, 120, step=7)
    T0 = sp["test"]["start_idx"]
    dates = pd.to_datetime(data.calendar["date"])
    a = max(0, T0 - hist_days)
    y = np.asarray(data.Y[s, a:])
    yhat = np.asarray(wide(cfg, model, "yhat")[s])
    qpol = np.asarray(wide(cfg, model, "qpolicy")[s])
    k = spec["policy"]["k_by_model"][model]
    df = pd.DataFrame({"date": dates.iloc[a:sp["D"]].to_numpy(), "actual": y})
    df["forecast ŷ (= q baseline)"] = np.nan
    df["stock q policy"] = np.nan
    df.loc[df["date"] >= dates.iloc[T0], "forecast ŷ (= q baseline)"] = yhat
    df.loc[df["date"] >= dates.iloc[T0], "stock q policy"] = qpol
    fut = future_frame(cfg.run_name, model, sid)
    if fut is not None and len(fut):
        df = pd.concat([df, pd.DataFrame({"date": fut["target_date"], "actual": np.nan,
                                          "forecast ŷ (= q baseline)": fut["y_hat"], "stock q policy": fut["q_policy"]})])
    if int(row["first_valid_idx"]) >= T0:
        st.warning("This series has no listed day before the test window — it is EXCLUDED from evaluation "
                   "(insufficient history); no backtest forecasts exist for it.")
    import altair as alt
    long = df.melt("date", var_name="series", value_name="units").dropna()
    color = alt.Scale(domain=["actual", "forecast ŷ (= q baseline)", "stock q policy"], range=[GRAY, BLUE, ORANGE])
    base = alt.Chart(long).encode(x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="units"),
                                  color=alt.Color("series:N", scale=color, legend=alt.Legend(orient="top", title=None)),
                                  tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("units:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"date": [dates.iloc[T0], dates.iloc[sp["D"]]],
                                   "label": ["test window starts", "future forecasts start"]})).mark_rule(
        strokeDash=[4, 4], color=GRAY).encode(x="date:T", tooltip=["label"])
    st.altair_chart((base.mark_line(strokeWidth=1.6) + rule).properties(height=330), use_container_width=True)
    test_y = np.asarray(data.Y[s, T0:])
    ok = ~np.isnan(test_y) & ~np.isnan(yhat)
    if ok.any():
        from rsp.metrics import nsc, wape
        cc = st.columns(4)
        cc[0].metric("Series test WAPE", f"{wape(test_y[ok], yhat[ok]) * 100:.1f}%" if test_y[ok].sum() else "undefined (no sales)")
        cc[1].metric("Units sold (test)", f"{test_y[ok].sum():,.0f}")
        cc[2].metric("Units forecast (test)", f"{yhat[ok].sum():,.0f}")
        cc[3].metric("NSC q=ŷ → policy",
                     f"{nsc(test_y[ok], yhat[ok], spec['policy']['cost']['c_u'], spec['policy']['cost']['c_o']):.2f} → "
                     f"{nsc(test_y[ok], qpol[ok], spec['policy']['cost']['c_u'], spec['policy']['cost']['c_o']):.2f}")
    tab = df[df["date"] >= dates.iloc[T0]].copy()
    tab["forecast_origin"] = tab["date"] - pd.Timedelta(days=H)
    tab["information cutoff"] = "end of " + tab["forecast_origin"].dt.strftime("%Y-%m-%d")
    tab["mode"] = np.where(tab["date"] < dates.iloc[sp["D"]], "historical backtest", "genuine future forecast")
    tab["model"] = M.DISPLAY[model]
    tab["policy"] = f"q = max(0, ŷ + {k}·σ28)"
    tab["date"] = tab["date"].dt.strftime("%Y-%m-%d (%a)")
    tab["forecast_origin"] = tab["forecast_origin"].dt.strftime("%Y-%m-%d")
    st.dataframe(tab[["date", "forecast_origin", "information cutoff", "mode", "model", "forecast ŷ (= q baseline)",
                      "stock q policy", "policy", "actual"]].iloc[::-1], hide_index=True, use_container_width=True, height=300)

# ----------------------------------------------------------------------------------------
elif page == "Live inference":
    st.title("Live inference with the frozen models")
    st.caption("Computes features on demand from data up to the forecast origin and runs the saved model "
               "(no training). Supported target dates: the test window (backtest, out-of-sample) and the 14 days "
               "after the last observed date (genuine future forecasts).")
    fc = get_forecaster(cfg)
    lo, hi = fc.supported_dates()
    meta = data.meta
    c = st.columns([2, 1, 1])
    _ex = np.flatnonzero(((meta["item_id"] == "FOODS_3_090") & (meta["store_id"] == "CA_3")).to_numpy())
    sid = c[0].selectbox("Series (item_store)", meta["id"].tolist(), index=int(_ex[0]) if len(_ex) else 0)
    model = c[1].selectbox("Model", MODELS, index=MODELS.index(spec["preferred_model"]), format_func=M.DISPLAY.get)
    target = c[2].date_input("Target date t", value=hi.date(), min_value=None, max_value=None)
    if st.button("Forecast", type="primary") or st.query_params.get("run") == "1":
        from rsp.forecast import ForecastError
        try:
            r = fc.forecast(sid, target, model)
        except ForecastError as e:
            st.error(str(e))
        else:
            (st.success if "future" in r.mode else st.info)(f"**Mode:** {r.mode}")
            cc = st.columns(4)
            cc[0].metric("Forecast ŷ", f"{r.y_hat:.2f} units")
            cc[1].metric("Stock q (baseline q=ŷ)", f"{r.q_baseline:.2f}")
            cc[2].metric(f"Stock q (policy, k={r.k_policy})", f"{r.q_policy:.2f}")
            cc[3].metric("Actual", "—" if r.actual is None else f"{r.actual:.0f}")
            st.markdown(f"- **Target date:** {r.target_date.date()}  \n- **Forecast origin:** {r.forecast_origin.date()}  \n"
                        f"- **Information cutoff:** {r.information_cutoff}  \n- **Model:** {M.DISPLAY[r.model]} "
                        f"(trained on targets ≤ {spec['training']['final_fit_target_cutoff']})")
            for n in r.notes:
                st.warning(n)
            with st.expander("Feature values used (all computed from data available at the origin)"):
                st.dataframe(pd.DataFrame({"feature": list(r.features), "value": list(r.features.values())}),
                             hide_index=True, use_container_width=True)
    st.caption(f"Supported range: {lo.date()} → {hi.date()}. Earlier dates are rejected because they lie inside the "
               "final models' training period (in-sample).")

# ----------------------------------------------------------------------------------------
elif page == "Model comparison":
    st.title("Model benchmarking")
    t1, t2, t3, t4 = st.tabs(["Validation (selection)", "Final test (frozen)", "PCA pipelines", "WRMSSE & Kaggle"])
    with t1:
        st.caption("All models: same 300k training rows (targets ≤ V−14), same validation rows, ~4 pre-declared configs each.")
        v = val_summary.copy()
        v["val_wape"] = (v["val_wape"] * 100).round(2)
        st.dataframe(v[["display", "val_wape", "n_configs", "tuning_fit_s_total", "params"]], hide_index=True,
                     use_container_width=True)
        fig("benchmark_validation_wape.png")
        with st.expander("Full tuning log"):
            table(cfg.results / "validation" / "tuning_log.csv")
    with t2:
        st.caption("Evaluated once after freezing. NSC uses the official course definition (c_u = 2, c_o = 1).")
        st.dataframe(test_metrics, hide_index=True, use_container_width=True)
        fig("benchmark_test_wape.png")
        fig("val_vs_test_wape.png")
    with t3:
        fig("pca_analysis.png")
        table(cfg.results / "validation" / "pca_explained_variance.csv")

    with t4:
        st.caption("WRMSSE = official M5 competition metric (12 aggregation levels, dollar-weighted). Supporting metric only: "
                   "WAPE remains the primary metric and the selection rule.")
        wp = cfg.results / "analysis" / "wrmsse" / "wrmsse_project_protocol.csv"
        if wp.exists():
            wr = read_csv(str(wp))
            st.markdown("**Project protocol** (each day 14 days ahead; not comparable to the leaderboard)")
            st.dataframe(wr.pivot(index="display", columns="window", values="wrmsse").sort_values("test").round(4),
                         use_container_width=True)
            fig("benchmark_test_wrmsse.png")
        else:
            st.info("run `python -m rsp.cli wrmsse --config ...` to produce the WRMSSE table")
        st.markdown("**Kaggle M5-Accuracy leaderboard check** (`kaggle/`, one origin, 28 days ahead)")
        st.dataframe(pd.DataFrame([
            {"split": "Public (_validation, d_1914–d_1941)", "our WRMSSE": 0.89904},
            {"split": "Private (_evaluation, d_1942–d_1969) — official", "our WRMSSE": 0.69985},
            {"split": "Competition winner (private)", "our WRMSSE": 0.52043}]), hide_index=True, use_container_width=True)
        st.caption("Kaggle scores as returned by the Kaggle late-submission system for kaggle/submission.csv.")

# ----------------------------------------------------------------------------------------
elif page == "Analyses (A · C · E)":
    st.title("Additional analyses")
    a, c, e = st.tabs(["A · Feature ablation", "C · Efficiency", "E · Error analysis"])
    with a:
        st.markdown("**Question:** which feature groups matter, for which models? Each group is removed in turn; "
                    "positive Δ = WAPE got worse = the group helped. (validation window)")
        fig("ablation_heatmap.png")
        table(cfg.results / "analysis" / "ablation" / "ablation_delta_pivot.csv")
        fig("importance_by_group.png")
    with c:
        st.markdown("**Question:** what does each model cost to train, run and store — and is it worth it?")
        fig("efficiency_tradeoff.png")
        fig("efficiency_scaling.png")
        table(cfg.results / "analysis" / "efficiency" / "efficiency_table.csv")
    with e:
        w = st.radio("Window", ["validation", "test"], horizontal=True,
                     help="Validation analyses guided development; test analyses are descriptive only.")
        tag = "val" if w == "validation" else "test"
        table(cfg.results / "analysis" / "errors" / w / "overall_error_profile.csv")
        for f in ["over_under", "by_demand_level", "by_day_class", "by_cat_id", "by_store_id", "by_history_at_origin",
                  "daily", "residual_vs_actual", "residual_correlation"]:
            fig(f"errors_{tag}_{f}.png")
        with st.expander("Hardest series"):
            table(cfg.results / "analysis" / "errors" / w / "hardest_series.csv")

# ----------------------------------------------------------------------------------------
elif page == "Data & EDA":
    st.title("Data, EDA and column audit")
    st.caption("EDA uses development data only (before the test window).")
    p = cfg.results / "eda" / "eda_summary.json"
    if p.exists():
        es = load_json(p)
        c = st.columns(4)
        c[0].metric("Valid series-days", f"{es['cells_valid']:,}")
        c[1].metric("Missing (not yet listed)", f"{es['cells_missing_not_listed']:,}")
        c[2].metric("Zero-sales share (valid days)", f"{es['zero_fraction_of_valid'] * 100:.1f}%")
        c[3].metric("Mean units / valid day", f"{es['mean_units_per_valid_day']:.2f}")
    for f in ["eda_total_sales_by_category.png", "eda_seasonality.png", "eda_store_category.png",
              "eda_distribution_zeros.png", "eda_missing_vs_zero.png", "eda_intermittency.png", "eda_events_snap.png"]:
        fig(f)
    st.subheader("Column availability audit")
    from rsp.audit import audit_tables
    raw, eng = audit_tables()
    st.dataframe(raw, hide_index=True, use_container_width=True)
    st.dataframe(eng, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------------------
elif page == "Export":
    st.title("Export predictions & stock recommendations")
    c = st.columns(3)
    model = c[0].selectbox("Model", avail, index=avail.index(spec["preferred_model"]), format_func=M.DISPLAY.get)
    kind = c[1].radio("Which predictions", ["test window (historical backtest)", "future (genuine forecasts)"])
    all_stores = sorted(data.meta["store_id"].unique())
    stores = c[2].multiselect("Stores (empty = all; all test rows ≈ 6M rows, large download)", all_stores,
                              default=all_stores[:1])
    sub = "test" if kind.startswith("test") else "future"
    p = cfg.preds_out / sub / f"{model}.parquet"
    if not p.exists():
        st.error(f"missing artifact {p.relative_to(ROOT)}")
    else:
        filters = [("store_id", "in", stores)] if stores else None
        df = pd.read_parquet(p, filters=filters)
        df["mode"] = "historical backtest" if sub == "test" else "genuine future forecast"
        st.caption(f"{len(df):,} rows. Columns include forecast_origin (= target_date − {H} days); "
                   "`y` (actual) appears only for the test window.")
        st.dataframe(df.head(200), hide_index=True, use_container_width=True)
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        st.download_button(f"Download CSV ({len(df):,} rows)", buf.getvalue(), file_name=f"{sub}_{model}.csv",
                           mime="text/csv", type="primary")
