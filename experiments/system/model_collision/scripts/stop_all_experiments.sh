#!/usr/bin/env bash
# Stop every benchmark started from this project (process groups recorded in logs/*/*/pids.txt),
# plus the experiment llama-server on port 8090. Other llama.cpp processes are left alone.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
pkill -TERM -f "$ROOT/scripts/run_(baseline|core_concurrent|full_realistic|stress)_experiment" 2>/dev/null
for f in "$ROOT"/logs/*/*/pids.txt; do
  [ -f "$f" ] || continue
  while read -r name pid _; do kill -TERM -- "-$pid" 2>/dev/null; done < "$f"
done
pkill -TERM -f "$ROOT/src/" 2>/dev/null
pkill -TERM -f "llama-server .*--port ${QWEN_PORT:-8090}" 2>/dev/null
sleep 3
pkill -KILL -f "$ROOT/src/" 2>/dev/null
pkill -KILL -f "llama-server .*--port ${QWEN_PORT:-8090}" 2>/dev/null
pkill -KILL -f "$ROOT/models/whisper.cpp/build/bin/whisper-cli" 2>/dev/null
echo "remaining project processes:"; pgrep -af "$ROOT|--port ${QWEN_PORT:-8090}" | grep -v pgrep || echo none
