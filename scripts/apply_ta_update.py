"""One-off, documented update after the course staff's clarifications (2026-11-19):

1. NSC: the official definition equals the stocking cost already implemented
   (c_u = 2, c_o = 1, / sum y). Only the label changes: result columns `nsc_prov_*` -> `nsc_*`.
   Values are unchanged; nothing is recomputed.
2. Boosting set: AdaBoost, Gradient Boosting, XGBoost, LightGBM. HistGradientBoosting and CatBoost
   are removed. Their outputs are moved to `archive_removed_models/` (not deleted), and the frozen
   specification gets an amendment note. The selected model (lowest validation WAPE) is unchanged
   (asserted), so no model is refitted and the test window is not re-evaluated.

Usage: .venv/bin/python scripts/apply_ta_update.py configs/full.yaml   (idempotent)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsp.config import load_config  # noqa: E402

REMOVED = ["hist_gradient_boosting", "catboost"]
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/full.yaml")
R, A = cfg.results, cfg.path("artifact_dir")
arch_r, arch_a = R / "archive_removed_models", A / "archive_removed_models"
arch_r.mkdir(parents=True, exist_ok=True)
arch_a.mkdir(parents=True, exist_ok=True)


def rename_cols(df):
    return df.rename(columns={c: c.replace("nsc_prov", "nsc") for c in df.columns})


def filter_csv(path: Path, col="model"):
    if not path.exists():
        return
    df = rename_cols(pd.read_csv(path))
    if col in df.columns and df[col].isin(REMOVED).any():
        df[df[col].isin(REMOVED)].to_csv(arch_r / f"{path.parent.name}__{path.name}", index=False)
        df = df[~df[col].isin(REMOVED)]
    df.to_csv(path, index=False)


# 1+2: result tables
for p in [R / "validation" / "tuning_log.csv", R / "validation" / "validation_summary.csv",
          R / "validation" / "policy_selection.csv", R / "final" / "test_metrics.csv",
          R / "analysis" / "ablation" / "ablation_results.csv", R / "analysis" / "efficiency" / "scaling_results.csv"]:
    filter_csv(p)
for p in (R / "validation").glob("policy_k_curve_*.csv"):
    if any(m in p.name for m in REMOVED):
        shutil.move(str(p), arch_r / p.name)
    else:
        rename_cols(pd.read_csv(p)).to_csv(p, index=False)

# selection unchanged?
vs = pd.read_csv(R / "validation" / "validation_summary.csv")
spec_p = R / "frozen_spec.json"
spec = json.loads(spec_p.read_text())
ml = vs[~vs["model"].str.startswith("baseline")].sort_values("val_wape")
assert ml.iloc[0]["model"] == spec["preferred_model"], "selection would change - stop and review"

# frozen spec amendment (no re-freeze)
for key in ("best_params",):
    for m in REMOVED:
        spec[key].pop(m, None)
for key in ("k_by_model", "k_by_ratio"):
    for m in REMOVED:
        spec["policy"][key].pop(m, None)
spec["policy"]["cost"] = spec["policy"].pop("cost_provisional", spec["policy"].get("cost"))
spec.setdefault("amendments", [])
if not any(a.get("id") == "ta-2026-11-19" for a in spec["amendments"]):
    spec["amendments"].append({
        "id": "ta-2026-11-19", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "nsc": "official definition supplied by course staff = implemented formula (c_u=2, c_o=1, /sum y); label only",
        "boosting": "TA set: adaboost, gradient_boosting, xgboost, lightgbm; removed " + ", ".join(REMOVED)
                    + " (outputs archived). Preferred model unchanged; no refit, test not re-evaluated."})
spec_p.write_text(json.dumps(spec, indent=2))

# artifacts of removed models -> archive
for sub in ["models/final", "predictions/test", "predictions/future", "predictions/val", "predictions/test_wide"]:
    d = A / sub
    if not d.exists():
        continue
    for p in d.iterdir():
        if any(p.name.startswith(m + ".") or p.name.startswith(m + "_") for m in REMOVED):
            (arch_a / sub).mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), arch_a / sub / p.name)
print("update applied; preferred model:", spec["preferred_model"])
