#!/usr/bin/env bash
# Status and lifecycle of the server this recipe started.
#   bash scripts/guard.sh status   one snapshot: process, endpoint, memory, log tail
#   bash scripts/guard.sh watch    poll until this server serves $PACK_NAME, the process dies, or MAX_MIN (default 15) passes
#   bash scripts/guard.sh stop     stop the server this recipe started
# Only the PID in server.pid is ever signalled (SIGTERM, then SIGKILL after 30 s), and only after its command line
# is checked against this folder's config.yml. Nothing is matched by port or by process name.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
MODE="${1:-status}"
PIDFILE="$RUN_DIR/server.pid"
CONFIG_PATH="$RUN_DIR/config.yml"
pid=$(cat "$PIDFILE" 2>/dev/null || true)

alive() { [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid" 2>/dev/null | cut -c1)" != Z ]]; }
is_ours() { [[ -n "$pid" ]] && ps -o args= -p "$pid" 2>/dev/null | grep -qF -- "$CONFIG_PATH"; }
endpoint() { api_curl -s -m 5 -o /dev/null -w '%{http_code}' "http://$HOST:$PORT/v1/models" 2>/dev/null || true; }
serves_pack() { api_curl -s -m 5 "http://$HOST:$PORT/v1/models" 2>/dev/null | grep -qF -- "\"$PACK_NAME\""; }

snapshot() {
  echo "date: $(date -Is 2>/dev/null || date)"
  if alive; then echo "process: running (pid $pid)"; else echo "process: not running"; fi
  echo "endpoint: $(endpoint)"
  local smi
  smi=$(command -v nvidia-smi || true)
  if [[ -n "$smi" ]]; then "$smi" --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'; fi
  awk '/MemAvailable|SwapFree/ {printf "%s %.1f GiB\n", $1, $2 / 1048576}' /proc/meminfo 2>/dev/null | sed 's/^/mem: /'
  echo "log_tail:"
  tail -n 5 "$RUN_DIR/server.log" 2>/dev/null | cut -c1-200
  true
}

case "$MODE" in
  status) snapshot ;;
  stop)
    if alive && is_ours; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 30); do alive || break; sleep 1; done
      if alive; then kill -KILL "$pid" 2>/dev/null || true; sleep 1; fi
      if alive; then echo "pid $pid still alive after SIGKILL"; exit 1; fi
      echo "stopped pid $pid"
    elif alive; then
      echo "pid $pid is not the server this recipe started (config path mismatch); not signalling it"
      exit 1
    else
      echo "not running"
    fi
    rm -f "$PIDFILE"
    if [[ "$(endpoint)" == 200 ]]; then echo "note: something still answers on $HOST:$PORT; it is not this recipe's process, so it was left alone"; fi
    ;;
  watch)
    start=$(date +%s)
    while :; do
      el=$(( $(date +%s) - start ))
      if alive && [[ "$(endpoint)" == 200 ]] && serves_pack; then
        echo "MILESTONE=SERVE_UP after ${el}s"; snapshot; exit 0
      fi
      if ! alive; then echo "MILESTONE=SERVE_DEAD after ${el}s"; snapshot; exit 1; fi
      if (( el > ${MAX_MIN:-15} * 60 )); then echo "MILESTONE=TIMEOUT after ${el}s"; snapshot; exit 1; fi
      sleep 3
    done
    ;;
  *) echo "usage: guard.sh status|watch|stop"; exit 2 ;;
esac
