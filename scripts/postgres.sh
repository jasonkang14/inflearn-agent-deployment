#!/usr/bin/env bash
# 3.2 — Postgres 컨테이너 하나를 손으로 띄운다 (5.2에서 docker compose가 대신한다)
#   scripts/postgres.sh start | stop | psql [-c "SQL"]
# 볼륨(agent_pgdata)에 데이터를 두므로 컨테이너를 지워도 대화 기록은 남는다.
# 호스트 포트는 PG_PORT(기본 5432) — 바꾸면 .env의 DATABASE_URL 포트도 같이 바꾼다.
set -u
NAME=agent-postgres
PG_PORT="${PG_PORT:-5432}"
case "${1:-}" in
  start)
    if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
      docker start "$NAME" >/dev/null || exit 1   # 이미 있으면 다시 켜기만 (두 번 start해도 실패하지 않게)
      PG_PORT=$(docker port "$NAME" 5432/tcp | head -1 | sed 's/.*://')   # 포트는 처음 만들 때 정해진 그대로
    else
      docker run -d --name "$NAME" -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=agent \
        -p "$PG_PORT":5432 -v agent_pgdata:/var/lib/postgresql/data postgres:17-alpine >/dev/null || exit 1
    fi
    for _ in $(seq 1 30); do
      docker exec "$NAME" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && { echo "postgres ready — postgresql://postgres:postgres@localhost:$PG_PORT/agent"; exit 0; }
      sleep 1
    done
    echo "postgres not ready"; exit 1 ;;
  stop) docker rm -f "$NAME" >/dev/null && echo "removed $NAME (볼륨 agent_pgdata는 유지)" ;;
  psql) shift; docker exec -i "$NAME" psql -U postgres -d agent "$@" ;;
  *) echo "usage: $0 start|stop|psql [-c SQL]"; exit 2 ;;
esac
