import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsp.config import load_config  # noqa: E402
from rsp.data import M5Data, build_calendar  # noqa: E402


@pytest.fixture(scope="session")
def synth() -> M5Data:
    """Small synthetic dataset with known values, launches and prices (real calendar)."""
    rng = np.random.default_rng(0)
    cal = build_calendar(pd.read_csv(ROOT / "Dataset" / "calendar.csv").iloc[:840])
    D = 800
    items, stores = ["FOODS_1_001", "HOBBIES_1_002"], ["CA_1", "TX_1", "WI_1"]
    rows = [(i, s) for i in items for s in stores]
    S = len(rows)
    Y = rng.poisson(3, size=(S, D)).astype(np.float32)
    first = np.array([0, 0, 100, 0, 400, 0])
    for k, f in enumerate(first):
        Y[k, :f] = np.nan
    price = np.full((S, len(cal)), np.nan, np.float32)
    for k, f in enumerate(first):
        wk = np.arange(len(cal)) // 7
        price[k, f - f % 7:] = (2.0 + 0.01 * wk[f - f % 7:]).astype(np.float32)
    meta = pd.DataFrame({"series_idx": np.arange(S), "id": [f"{i}_{s}" for i, s in rows],
                         "item_id": [i for i, _ in rows], "dept_id": [i[:-4] for i, _ in rows],
                         "cat_id": [i.split("_")[0] for i, _ in rows], "store_id": [s for _, s in rows],
                         "state_id": [s[:2] for _, s in rows], "first_valid_idx": first})
    for c in ("dept_id", "cat_id", "store_id", "state_id"):
        meta[c.replace("_id", "_code")] = pd.Categorical(meta[c], categories=sorted(meta[c].unique())).codes
    split = {"D": D, "test": {"start_idx": 720, "fit_target_cutoff_idx": 706},
             "validation": {"start_idx": 640, "fit_target_cutoff_idx": 626}}
    return M5Data(Y=Y, price=price, meta=meta, calendar=cal, split=split)


@pytest.fixture(scope="session")
def smoke_cfg():
    """Smoke-run artifacts (built once if missing: ~1 minute, < 1 GB RAM)."""
    cfg = load_config("configs/smoke.yaml")
    if not (cfg.results / "final" / "test_metrics.csv").exists():
        for st in ["prepare", "tune", "freeze", "final"]:
            subprocess.run([sys.executable, "-m", "rsp.cli", st, "--config", "configs/smoke.yaml", "--force"],
                           cwd=ROOT, check=True)
    return cfg
