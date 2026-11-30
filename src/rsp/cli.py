"""Command-line entry point.

    python -m rsp.cli <stage> --config configs/full.yaml

Stages (in order): prepare, eda, tune, ablation, efficiency_scaling, freeze, final,
future, efficiency, errors, wrmsse, report. `all` runs every stage in that order.
"""
from __future__ import annotations

import argparse
import logging
import sys
import traceback

from .config import load_config, setup_logging, update_run_status

STAGES = ["prepare", "eda", "tune", "ablation", "efficiency_scaling", "freeze", "final", "future", "efficiency",
          "errors", "wrmsse", "report"]


def run_stage(stage: str, cfg, args):
    if stage == "prepare":
        from .data import prepare
        return prepare(cfg)
    if stage == "eda":
        from .eda import run_eda
        return run_eda(cfg)
    if stage == "tune":
        from .pipeline import tune
        return tune(cfg, only=args.models, force=args.force)
    if stage == "ablation":
        from .analysis.ablation import run_ablation
        return run_ablation(cfg, force=args.force)
    if stage == "efficiency_scaling":
        from .analysis.efficiency import run_scaling
        return run_scaling(cfg, force=args.force)
    if stage == "freeze":
        from .pipeline import freeze
        return freeze(cfg)
    if stage == "final":
        from .pipeline import final
        return final(cfg, force=args.force)
    if stage == "future":
        from .pipeline import run_future
        return run_future(cfg)
    if stage == "efficiency":
        from .analysis.efficiency import run_efficiency
        return run_efficiency(cfg)
    if stage == "errors":
        from .analysis.errors import run_errors
        return run_errors(cfg)
    if stage == "wrmsse":
        from .analysis.wrmsse_eval import run_wrmsse
        return run_wrmsse(cfg)
    if stage == "report":
        from .report_assets import build_report_assets
        return build_report_assets(cfg)
    raise SystemExit(f"unknown stage {stage}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retail Stock Planning pipeline")
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("--models", nargs="*", default=None, help="tune: restrict to these models")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    stages = STAGES if args.stage == "all" else [args.stage]
    for st in stages:
        logging.getLogger("rsp").info("=== stage %s (%s) ===", st, cfg.run_name)
        try:
            run_stage(st, cfg, args)
        except Exception as e:  # log stage failure before exiting
            update_run_status(cfg, st, "failed", error=repr(e))
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
