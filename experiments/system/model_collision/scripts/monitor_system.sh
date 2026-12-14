#!/usr/bin/env bash
# Usage: monitor_system.sh <out_dir> [exp_id] [duration_sec(0=until killed)]
# Writes system_metrics.csv, process_metrics.csv, thermal_metrics.csv, dmesg_oom.log into <out_dir>.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/logs/system}"; EXP="${2:-none}"; DUR="${3:-0}"
mkdir -p "$OUT"
exec python3 "$ROOT/src/monitor_system.py" --out "$OUT" --exp-id "$EXP" --duration "$DUR"
