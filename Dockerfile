# syntax=docker/dockerfile:1
# 5.1 — uv 멀티스테이지 빌드
#
# 1단계(builder): 의존성만 먼저 설치 → 코드가 바뀌어도 의존성 레이어는 캐시된다
# 2단계(runtime): .venv와 코드만 복사 → 빌드 도구가 없는 작은 이미지
#
# 비밀(.env)은 이미지에 넣지 않는다 — 실행 시점에 env로 주입한다 (docker run --env-file / compose env_file).
# 초심자형(docker/Dockerfile.naive: COPY . .)과 비교해 보라 — 그쪽은 .env·.venv·.git이 이미지에 들어간다.

FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# 의존성 레이어 (pyproject/uv.lock만 복사 → 코드 변경 시에도 캐시 유지). --no-dev: 측정·자동화 도구는 이미지에 없다
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# 앱 코드 — 다시 sync: 6.1부터 [build-system]이 생기면 app 패키지도 설치된다 (서버는 WORKDIR에서 app을 찾는다)
COPY app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


FROM python:3.13-slim
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY app ./app
COPY static ./static
# 7.1 캐시 프라이머 — 빠뜨리면 컨테이너에서만 FileNotFoundError (Dockerfile 주석은 반드시 별도 줄에)
COPY prompts ./prompts
# 9.1 하이브리드 검색의 BM25 인덱스 재료 (원문)
COPY documents ./documents

# 벡터DB·세션DB는 이미지에 없다 — 볼륨 마운트(5.1) 또는 전용 컨테이너(5.2)로 연결한다
EXPOSE 8000
# slim 이미지에는 curl이 없다 → 파이썬으로 헬스체크 (docker ps의 healthy/unhealthy 표시 — 5.1에서 확인)
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)" || exit 1

# 워커 수는 환경 변수로 (8.1에서 2로) · exec: sh 대신 uvicorn이 PID 1 → docker stop의 SIGTERM을 받아 정상 종료(없으면 10초 뒤 강제 종료)
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-1}"]
