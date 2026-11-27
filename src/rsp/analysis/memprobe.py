"""Reliable fit-time and peak-memory measurement for ONE model fit, in a fresh process.

Why a separate process: the RSS of a long-running Python process is dominated by data it already
holds and by memory the allocator keeps after earlier fits, so in-process sampling under-reports
(it showed 0 MB for some models). Here we start clean, load only the training matrix, record the
baseline RSS, fit, and read the kernel's own high-water mark (VmHWM). The difference is the
memory needed by the fit itself.

Usage (called by efficiency.run_scaling):
    python -m rsp.analysis.memprobe <X.npy> <y.npy> <model_name> <params.json> <seed> <out_model.joblib>
Prints one JSON line: {"fit_s": ..., "baseline_mb": ..., "peak_mb": ..., "fit_peak_mb": ...}
"""
from __future__ import annotations

import json
import sys
import time


def _status_mb(key: str) -> float:
    """VmRSS / VmHWM in MB. Linux reads /proc; other systems fall back to psutil / resource (less precise)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024.0      # kB -> MB
    except OSError:
        pass
    import psutil
    mi = psutil.Process().memory_info()
    if key == "VmRSS":
        return mi.rss / 2**20
    if hasattr(mi, "peak_wset"):                              # Windows: peak working set
        return mi.peak_wset / 2**20
    import resource                                           # macOS: ru_maxrss in bytes
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024.0


def _reset_hwm():
    """Reset the kernel's peak-RSS counter so it starts from the current RSS (Linux)."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def main(argv):
    x_path, y_path, name, params_json, seed, out_path = argv
    import joblib
    import numpy as np

    from rsp import models as M
    from rsp.features import ALL_FEATURES
    X = np.load(x_path)
    y = np.load(y_path)
    params = json.loads(params_json)
    model = M.make_model(name, params, ALL_FEATURES, int(seed))
    reset_ok = _reset_hwm()
    base = _status_mb("VmRSS")
    t0 = time.perf_counter()
    model.fit(X, y)
    fit_s = time.perf_counter() - t0
    peak = _status_mb("VmHWM")
    joblib.dump(model, out_path)
    print(json.dumps({"fit_s": fit_s, "baseline_mb": base, "peak_mb": peak,
                      "fit_peak_mb": max(peak - base, 0.0), "hwm_reset": reset_ok}))


if __name__ == "__main__":
    main(sys.argv[1:])
