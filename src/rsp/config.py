"""Configuration loading, paths, run metadata and small I/O helpers."""
from __future__ import annotations

import json
import logging
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger("rsp")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


class Config(dict):
    """dict with attribute access and resolved paths."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def path(self, key: str) -> Path:
        p = Path(self[key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def data_out(self) -> Path:
        return self.path("artifact_dir") / "data"

    @property
    def models_out(self) -> Path:
        return self.path("artifact_dir") / "models"

    @property
    def preds_out(self) -> Path:
        return self.path("artifact_dir") / "predictions"

    @property
    def results(self) -> Path:
        return self.path("results_dir")

    @property
    def figures(self) -> Path:
        return self.path("figures_dir")


def load_config(path: str | os.PathLike) -> Config:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p) as f:
        cfg = Config(yaml.safe_load(f))
    cfg["config_path"] = str(p)
    for d in (cfg.data_out, cfg.models_out, cfg.preds_out, cfg.results, cfg.figures):
        d.mkdir(parents=True, exist_ok=True)
    return cfg


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def hardware_info() -> dict:
    import psutil
    import sklearn
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu_used": False,
        "sklearn": sklearn.__version__,
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    for mod in ("numpy", "pandas", "lightgbm", "xgboost", "catboost"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            info[mod] = None
    return info


def update_run_status(cfg: Config, stage: str, status: str, **extra):
    """Append-only record of which stages ran, when, and whether they succeeded."""
    p = cfg.results / "run_metadata.json"
    meta = load_json(p) if p.exists() else {"run_name": cfg.run_name, "config_path": cfg.config_path,
                                            "stages": {}}
    meta["hardware"] = hardware_info()
    meta["stages"][stage] = {"status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    save_json(meta, p)


@contextmanager
def timed(label: str, store: dict | None = None):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    log.info("%s: %.1fs", label, dt)
    if store is not None:
        store[label] = dt
