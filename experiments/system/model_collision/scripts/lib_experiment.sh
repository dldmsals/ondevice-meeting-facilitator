#!/usr/bin/env bash
# Shared experiment runner. Source it, then:
#   exp_begin <exp_id> <group: baseline|concurrent|stress> <measure_s> <warmup_s>
#   exp_model <qwen|whisper|whisper_small|fd|fl|ke|tts> <mode>      (repeat per model)
#   exp_run                                                           (barrier start, wait, cleanup)
# Every model runs as its own process group (setsid) so cleanup also kills children (llama-server, ffmpeg, whisper-cli).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
ABORT_TEMP_C="${ABORT_TEMP_C:-100}"     # stress watchdog: any cpu/gpu/nsp/ddr zone >= this aborts
BARRIER_S="${BARRIER_S:-10}"

exp_begin() {
  EXP_ID="$1"; GROUP="$2"; MEAS="$3"; WARM="$4"
  OUT="$ROOT/logs/$GROUP/$EXP_ID"; mkdir -p "$OUT"
  : > "$OUT/pids.txt"; echo "name,pid,mode,rc,start,end" > "$OUT/status.csv"
  MODELS=(); MODES=(); PIDS=(); ABORT_REASON=""
  {
    echo "exp_id=$EXP_ID group=$GROUP measure_s=$MEAS warmup_s=$WARM barrier_s=$BARRIER_S"
    date -Is; uname -a; grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo
    for z in /sys/class/thermal/thermal_zone*; do printf '%s=%s ' "$(cat "$z/type")" "$(cat "$z/temp")"; done; echo
    cat /sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq | tr '\n' ' '; echo
    ps -eo pid,comm,rss,pcpu --sort=-rss | head -15
  } > "$OUT/env_snapshot.txt" 2>&1
  [ -f "$ROOT/results/model_checksums.txt" ] && cp "$ROOT/results/model_checksums.txt" "$OUT/"
}

exp_model() { MODELS+=("$1"); MODES+=("$2"); }

_cmd() {  # name mode start_at -> command line
  local n="$1" m="$2" s="$3"
  local common=(--mode "$m" --duration "$MEAS" --warmup "$WARM" --start-at "$s" --exp-id "$EXP_ID")
  case "$n" in
    qwen)          echo "$ROOT/scripts/run_qwen_benchmark.sh $m $MEAS $EXP_ID $OUT $s $WARM" ;;
    whisper)       echo "$ROOT/scripts/run_whisper_benchmark.sh $m $MEAS $EXP_ID $OUT $s $WARM base" ;;
    whisper_small) echo "$ROOT/scripts/run_whisper_benchmark.sh $m $MEAS $EXP_ID $OUT $s $WARM small" ;;
    fd)  echo "$PY $ROOT/src/face_detection_benchmark.py ${common[*]} --out $OUT/face_detection.csv" ;;
    fl)  echo "$PY $ROOT/src/face_landmark_benchmark.py ${common[*]} --out $OUT/face_landmark.csv" ;;
    ke)  echo "$PY $ROOT/src/koelectra_benchmark.py ${common[*]} --out $OUT/koelectra.csv" ;;
    tts) echo "$PY $ROOT/src/tts_benchmark.py ${common[*]} --out $OUT/tts.csv" ;;
    melo) echo "$ROOT/.venv-melo/bin/python $ROOT/src/melotts_benchmark.py ${common[*]} --out $OUT/melotts.csv" ;;
    odas) echo "$PY $ROOT/src/odas_benchmark.py ${common[*]} --out $OUT/odas.csv" ;;
    *) echo "unknown model $n" >&2; return 1 ;;
  esac
}

exp_cleanup() {
  for p in "${PIDS[@]}" "${MONPID:-}"; do [ -n "$p" ] && kill -TERM -- "-$p" 2>/dev/null; done
  sleep 3
  for p in "${PIDS[@]}" "${MONPID:-}"; do [ -n "$p" ] && kill -KILL -- "-$p" 2>/dev/null; done
  # llama-server started by this experiment listens on QWEN_PORT (8090); never touch other llama processes
  pkill -f "llama-server .*--port ${QWEN_PORT:-8090}" 2>/dev/null
  pkill -f "$ROOT/models/odas/build/bin/odaslive" 2>/dev/null
  true
}

_max_temp() {  # max over cpu*/cpuss*/gpuss*/nspss*/ddr zones, in C
  local mx=0 z t
  for z in /sys/class/thermal/thermal_zone*; do
    case "$(cat "$z/type")" in cpu*|gpuss*|nspss*|ddr*) t=$(cat "$z/temp"); [ "$t" -gt "$mx" ] && mx=$t ;; esac
  done
  echo $(( mx / 1000 ))
}

exp_run() {
  local stop_on_crash="${STOP_ON_CRASH:-0}"
  trap 'ABORT_REASON="signal"; exp_cleanup; _finish; exit 130' INT TERM
  setsid "$ROOT/scripts/monitor_system.sh" "$OUT/system" "$EXP_ID" 0 > "$OUT/monitor.log" 2>&1 &
  MONPID=$!
  local start_at; start_at=$(python3 -c "import time; print(f'{time.time() + $BARRIER_S:.3f}')")
  echo "start_at=$start_at" >> "$OUT/env_snapshot.txt"
  local i
  for i in "${!MODELS[@]}"; do
    local n="${MODELS[$i]}" m="${MODES[$i]}"
    # shellcheck disable=SC2046
    setsid bash -c "exec $(_cmd "$n" "$m" "$start_at")" > "$OUT/${n}.stdout.log" 2> "$OUT/${n}.stderr.log" &
    PIDS+=($!); echo "$n $! $m $(date +%s)" >> "$OUT/pids.txt"
  done
  local deadline=$(( $(date +%s) + BARRIER_S + ${WARM%.*} + ${MEAS%.*} + 240 ))
  declare -A RC END
  while :; do
    local alive=0
    for i in "${!PIDS[@]}"; do
      local p="${PIDS[$i]}"
      if [ -z "${RC[$i]:-}" ]; then
        if kill -0 "$p" 2>/dev/null; then alive=1
        else wait "$p"; RC[$i]=$?; END[$i]=$(date +%s)
          if [ "${RC[$i]}" != 0 ] && [ "$stop_on_crash" = 1 ]; then ABORT_REASON="process ${MODELS[$i]} exited rc=${RC[$i]}"; fi
        fi
      fi
    done
    [ "$alive" = 0 ] && break
    [ "$(date +%s)" -ge "$deadline" ] && { ABORT_REASON="global timeout"; break; }
    if [ "$GROUP" = stress ]; then
      local t; t=$(_max_temp)
      [ "$t" -ge "$ABORT_TEMP_C" ] && ABORT_REASON="temperature ${t}C >= ${ABORT_TEMP_C}C"
      [ -s "$OUT/system/dmesg_oom.log" ] && grep -qiE 'oom|killed process' "$OUT/system/dmesg_oom.log" && ABORT_REASON="OOM in kernel log"
    fi
    [ -n "$ABORT_REASON" ] && break
    sleep 2
  done
  exp_cleanup
  for i in "${!PIDS[@]}"; do
    if [ -z "${RC[$i]:-}" ]; then wait "${PIDS[$i]}" 2>/dev/null; RC[$i]="killed($?)"; END[$i]=$(date +%s); fi
    echo "${MODELS[$i]},${PIDS[$i]},${MODES[$i]},${RC[$i]},$(awk -v n="${MODELS[$i]}" '$1==n{print $4}' "$OUT/pids.txt"),${END[$i]}" >> "$OUT/status.csv"
  done
  _finish
  trap - INT TERM
}

_finish() {
  echo "abort_reason=${ABORT_REASON:-none}" >> "$OUT/env_snapshot.txt"
  echo "[$(date +%T)] $EXP_ID finished abort_reason=${ABORT_REASON:-none}"
}
