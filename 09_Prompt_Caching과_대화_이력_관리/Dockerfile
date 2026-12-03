# docker-image — 멀티스테이지 빌드: docker build -t inhouse-agent .

# 1단계: 의존성 설치
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/
WORKDIR /app
# .pyc를 미리 만들어 기동을 빠르게
ENV UV_COMPILE_BYTECODE=1

# 의존성 먼저 — 코드만 바뀌면 이 층은 캐시
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# 2단계: 실행 — .venv와 코드만 (WORKDIR은 1단계와 같아야 한다)
FROM python:3.13-slim
WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY server/app ./app
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

# slim에는 curl이 없어 파이썬으로 확인
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]

# exec 형식: uvicorn이 SIGTERM을 직접 받는다 (FastAPI 문서의 fastapi run 대신 uvicorn)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
