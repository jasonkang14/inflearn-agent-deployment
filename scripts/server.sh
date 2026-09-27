#!/usr/bin/env bash
# 호스트 uvicorn 개발 서버 관리 (Part 1 회차용 — 5.2부터는 docker compose)
#   scripts/server.sh start [uvicorn args...]   예: start --workers 2
#   scripts/server.sh stop | restart [args...] | status | logs [N]
# 환경 변수(CHECKPOINTER=postgres 등)는 그대로 서버 프로세스에 전달된다.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data"
LOG="$ROOT/data/server.log"; PIDF="$ROOT/data/server.pid"; PORT="${PORT:-8000}"

stop() {
  if [ -f "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null; fi
  pkill -f "uvicorn app.main:app" 2>/dev/null
  for _ in $(seq 1 20); do lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1 || break; sleep 0.25; done
  rm -f "$PIDF"; echo "stopped"
}
start() {
  if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then echo "port $PORT busy"; lsof -iTCP:"$PORT" -sTCP:LISTEN; return 1; fi
  cd "$ROOT" || exit 1
  : > "$LOG"
  nohup "$ROOT/.venv/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" "$@" >> "$LOG" 2>&1 &
  echo $! > "$PIDF"
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then echo "started pid=$(cat "$PIDF") port=$PORT args=[$*]"; return 0; fi
    sleep 0.5
  done
  echo "failed to start; log:"; tail -30 "$LOG"; return 1
}
case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  restart) shift; stop; start "$@" ;;
  status) lsof -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || echo "not listening on $PORT"; [ -f "$PIDF" ] && echo "pid=$(cat "$PIDF")" ;;
  logs) tail -n "${2:-40}" "$LOG" ;;
  *) echo "usage: $0 start|stop|restart|status|logs"; exit 2 ;;
esac
