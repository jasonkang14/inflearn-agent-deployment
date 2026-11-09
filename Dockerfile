# 3.1 — uv 멀티스테이지 빌드. 저장소 루트에서: docker build -t inhouse-agent .
#
# 이미지에는 실행에 필요한 것만(.venv + app). 비밀·DB 주소·벡터DB는 실행할 때 밖에서 넣는다.

# --- 1단계: 의존성 설치. uv는 이 단계에만 있다 ---
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1

# 잘 안 바뀌는 것부터 복사한다 — 코드를 고쳐도 이 층은 캐시에서 나온다. --no-dev: 측정·자동화 도구는 이미지에 없다.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# --- 2단계: 실행. 1단계에서 .venv만 가져온다 ---
FROM python:3.13-slim
# .venv 안의 경로가 /app 기준이라 1단계와 같은 WORKDIR이어야 한다
WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY server/app ./app
ENV PATH="/app/.venv/bin:$PATH"

# 벡터DB는 이미지에 없다 — 실행할 때 /app/inhouse_collection에 붙인다
EXPOSE 8000

# slim 이미지에는 curl이 없어서 파이썬으로 묻는다. docker ps에 (healthy)로 보인다.
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]

# exec 형식(대괄호) — uvicorn이 PID 1이 되어 docker stop의 SIGTERM을 직접 받고, lifespan을 닫고 끝난다.
# FastAPI 문서는 `fastapi run`이지만 이 강의는 처음부터 같은 uvicorn을 직접 부른다. 워커 수는 uvicorn이 읽는 WEB_CONCURRENCY로.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
