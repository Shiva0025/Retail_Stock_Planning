"""Check that this computer is ready to run the project, and say exactly what to fix if not.

Usage (from the project folder):   python scripts/check_setup.py
It only reads files; it changes nothing.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTED_PYTHON = (3, 14)
problems: list[str] = []
notes: list[str] = []


def ok(msg):
    print(f"  [OK]    {msg}")


def fail(msg, fix):
    print(f"  [FIX]   {msg}\n          -> {fix}")
    problems.append(msg)


def note(msg):
    print(f"  [NOTE]  {msg}")
    notes.append(msg)


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


print("\n1. Python")
v = sys.version_info
if v[:2] == TESTED_PYTHON:
    ok(f"Python {platform.python_version()} (the version the results were produced with)")
elif v >= (3, 12):
    note(f"Python {platform.python_version()}: supported (the exact package versions install on 3.12-3.14), "
         "but the results were produced with 3.14")
else:
    fail(f"Python {platform.python_version()} is too old (the exact package versions need 3.12 or newer)",
         "install Python 3.14 from https://www.python.org/downloads/ and recreate the environment")
if sys.prefix == sys.base_prefix:
    fail("you are not using the project's virtual environment",
         "activate it first (README, step 'Create the Python environment'), then run this check again")
else:
    ok(f"virtual environment active ({sys.prefix})")

print("\n2. Python packages")
lock = {}
for line in (ROOT / "requirements-lock.txt").read_text().splitlines():
    line = line.split(";")[0].strip()
    if "==" in line and not line.startswith("#"):
        k, ver = line.split("==")
        lock[k.lower()] = ver
missing, different = [], []
for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "pyarrow", "joblib", "pyyaml",
            "psutil", "matplotlib", "streamlit", "altair", "pytest"]:
    try:
        have = md.version(pkg)
        if pkg in lock and have != lock[pkg]:
            different.append(f"{pkg} {have} (results used {lock[pkg]})")
    except md.PackageNotFoundError:
        missing.append(pkg)
if missing:
    fail("missing packages: " + ", ".join(missing), "python -m pip install -r requirements-lock.txt")
else:
    ok("all required packages installed")
if different:
    note("versions differ from the ones used for the results (fine for the app; retrained numbers may differ "
         "in the last digits): " + "; ".join(different))
try:
    import rsp  # noqa: F401
    ok("project package `rsp` importable")
except ImportError:
    fail("project package `rsp` is not installed", "python -m pip install -e .")

print("\n3. Dataset (needed only for retraining and for the tests, not for the app)")
dv = ROOT / "results" / "full" / "data_validation.json"
expected = json.loads(dv.read_text()).get("data_files_sha256", {}) if dv.exists() else {}
ds = ROOT / "Dataset"
for name in ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]:
    p = ds / name
    if not p.exists():
        note(f"Dataset/{name} not found: fine for the app; needed to retrain or run the tests "
             "(README, section 'Get the dataset')")
    elif name in expected and sha256(p) != expected[name]:
        fail(f"Dataset/{name} differs from the file used for the results", "download it again from Kaggle")
    else:
        ok(f"Dataset/{name} (checksum matches the original)")

print("\n4. Pre-trained results (needed for the app and the report without retraining)")
art = ROOT / "artifacts" / "full"
key = [art / "data" / "Y.npy", art / "models" / "final" / "lightgbm.joblib",
       art / "predictions" / "test" / "lightgbm.parquet", art / "predictions" / "test_wide" / "_y.npy",
       art / "predictions" / "val" / "_y.npy", art / "predictions" / "future" / "lightgbm.parquet"]
if all(p.exists() for p in key):
    ok("installed (run `python scripts/get_artifacts.py --verify` for a full byte-by-byte check)")
else:
    fail("pre-trained results are not installed",
         "download the zip from Google Drive and run `python scripts/get_artifacts.py` (README, section "
         "'Download the pre-trained results'), or retrain everything (README, section 'Retrain from scratch')")

print("\n5. Computer resources")
try:
    import psutil
    ram = psutil.virtual_memory().total / 2**30
    (ok if ram >= 12 else note)(f"{ram:.1f} GB RAM" + ("" if ram >= 12 else
                                 ": enough for the app; full retraining needs ~5 GB free per step (16 GB machine recommended)"))
except ImportError:
    pass
free = shutil.disk_usage(ROOT).free / 2**30
(ok if free >= 8 else fail)(f"{free:.0f} GB free disk space" if free >= 8 else f"only {free:.0f} GB free disk space",
                            *([] if free >= 8 else ["free at least 8 GB (dataset 0.5 GB + results 3.3 GB + zips + packages)"]))
cores = os.cpu_count() or 1
note(f"{cores} logical CPUs: retraining uses {max(1, cores - 4)} worker threads (change with RSP_N_JOBS); "
     "this changes only the speed, not the results")
if platform.system() != "Linux":
    note(f"{platform.system()}: scripts/run_capped.sh (memory cap) needs Linux; use `python -m rsp.cli ...` instead "
         "(README, 'Retrain from scratch')")

print("\nSummary:", "everything needed is in place." if not problems else
      f"{len(problems)} thing(s) to fix (see [FIX] lines above).")
sys.exit(1 if problems else 0)
