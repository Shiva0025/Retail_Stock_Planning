"""Run pipeline stages one after another, each in a fresh process (works on Linux, macOS and Windows).

Usage (from the project folder, virtual environment active):
    python scripts/run_stages.py configs/smoke.yaml all --force  # quick check, ~2 minutes (--force: redo everything)
    python scripts/run_stages.py configs/full.yaml all           # full retrain, ~9 hours
    python scripts/run_stages.py configs/full.yaml report        # one or more named stages

Why one process per stage: memory is fully returned to the system after each stage, so peak RAM stays at one
stage's need (~5 GB for the full run). On Linux with systemd, each stage additionally runs under a hard memory cap
(RSP_MEM_MAX, default 5G), exactly like scripts/run_capped.sh, so the pipeline, not your desktop, is stopped if RAM runs out.
Stops at the first failing stage. Finished stages save their results and are skipped/resumed on the next run.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsp.cli import STAGES  # noqa: E402


def capped() -> list[str]:
    if sys.platform.startswith("linux") and shutil.which("systemd-run"):
        probe = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True)
        if probe.returncode == 0:
            mem = os.environ.get("RSP_MEM_MAX", "5G")
            return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0"]
    return []


def main() -> None:
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    if len(args) < 2:
        sys.exit(__doc__)
    cfg, stages = args[0], args[1:]
    if stages == ["all"]:
        stages = STAGES
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        sys.exit(f"unknown stage(s) {unknown}; valid: {STAGES}")
    prefix = capped()
    print(f"config {cfg}; stages: {' '.join(stages)}; memory cap: {'on' if prefix else 'off (not Linux/systemd)'}")
    for st in stages:
        t0 = time.time()
        print(f"\n>>> stage {st}", flush=True)
        r = subprocess.run(prefix + [sys.executable, "-m", "rsp.cli", st, "--config", cfg] + (["--force"] if force else []),
                           cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"stage '{st}' failed (exit code {r.returncode}). See the messages above; "
                     "re-running the same command resumes from the last finished stage.")
        print(f"    stage {st} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\nAll requested stages finished.")


if __name__ == "__main__":
    main()
