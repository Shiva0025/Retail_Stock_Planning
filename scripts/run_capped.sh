#!/usr/bin/env bash
# Run one or more pipeline stages under a hard memory cap so the pipeline (not your desktop) is
# killed if RAM runs short.  Usage:  scripts/run_capped.sh <config> <stage> [<stage> ...]
# Env: RSP_MEM_MAX (default 5G), RSP_N_JOBS (default: logical cores - 4)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="$1"; shift
MEM="${RSP_MEM_MAX:-5G}"
for st in "$@"; do
  echo ">>> stage $st ($CFG) under MemoryMax=$MEM"
  if command -v systemd-run >/dev/null && systemd-run --user --scope -q true 2>/dev/null; then
    systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 \
      /usr/bin/time -f "    peak RSS %M KB, wall %e s" .venv/bin/python -m rsp.cli "$st" --config "$CFG"
  else
    /usr/bin/time -f "    peak RSS %M KB, wall %e s" .venv/bin/python -m rsp.cli "$st" --config "$CFG"
  fi
done
