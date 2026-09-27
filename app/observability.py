"""6.1 — 요청 단위 관측: 요청 ID · 구조화 로그 · LangSmith 트레이스 상관관계.

서비스에서 '느린 요청'을 조사하려면 세 가지가 **같은 ID**로 묶여야 한다:
  1) 클라이언트가 받은 응답 (X-Request-ID 헤더 + 본문 request_id)
  2) 서버 로그 한 줄 (JSON — 사람보다 수집기(CloudWatch·Loki·Datadog)를 위한 포맷)
  3) LangSmith 트레이스 (run metadata.request_id — app/chat_service.py의 run_config가 실어 보낸다)

LangSmith 트레이싱 자체는 환경 변수(LANGSMITH_TRACING=true)만으로 켜진다 — 코드 변경 없이
모든 LLM·도구 호출이 트레이스로 남는다. 여기서 추가하는 것은 HTTP 계층의 ID와 로그다.
"""

import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar

from starlette.middleware.base import BaseHTTPMiddleware

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
# 클라이언트가 보낸 X-Request-ID는 로그·트레이스·응답 헤더로 그대로 퍼진다 → 짧은 영숫자만 받고, 아니면 새로 발급
_RID_OK = re.compile(r"[A-Za-z0-9._-]{1,64}")

WORKER_PID = os.getpid()  # 8.1 멀티 워커 데모에서 "어느 워커가 답했나"를 구분한다


def current_request_id() -> str | None:
    """같은 요청을 처리하는 코드 어디서든(라우터·스트림 생성기·run_config) 현재 요청 ID를 읽는다."""
    return _request_id.get()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)) + f".{int(record.msecs):03d}",
            "level": record.levelname,
            "logger": record.name,
            "pid": record.process,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}) or {})
        return json.dumps(payload, ensure_ascii=False, default=str)  # 직렬화 못 하는 값이 섞여도 그 요청의 로그 줄을 잃지 않게


def setup_logging() -> logging.Logger:
    """uvicorn 기본 access 로그(한 줄짜리 텍스트)를 끄고 JSON 한 줄로 대체한다."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("app")
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    root.propagate = False
    logging.getLogger("uvicorn.access").disabled = True
    return root


logger = logging.getLogger("app")


class AccessLogMiddleware(BaseHTTPMiddleware):
    """요청마다 ID를 붙이고(클라이언트 것이 형식에 맞으면 존중), 끝나면 JSON 한 줄을 남긴다."""

    async def dispatch(self, request, call_next):
        rid = request.headers.get("X-Request-ID", "")
        rid = rid if _RID_OK.fullmatch(rid) else uuid.uuid4().hex[:12]
        token = _request_id.set(rid)
        request.state.request_id = rid
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            # 주의: 스트리밍 응답은 "본문 전송 시작까지"의 시간이다 (본문은 이후에도 흐른다)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            fields = {
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "latency_ms": latency_ms,
                "worker_pid": WORKER_PID,
            }
            fields.update(getattr(request.state, "log_fields", {}) or {})  # 핸들러가 남긴 요청별 지표(비용·토큰·모델)
            if request.url.path != "/healthz":
                logger.info("request", extra={"extra_fields": fields})
            _request_id.reset(token)
