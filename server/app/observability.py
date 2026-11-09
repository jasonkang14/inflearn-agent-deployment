"""요청마다 JSON 로그 한 줄 (3.3).

새 ID를 만들지 않는다. `run_id`가 이미 LangSmith 트레이스 id이고 응답 본문과 `done` 이벤트에 들어 있다 →
로그 한 줄에 같은 값을 실으면 응답 · 로그 · 트레이스가 이어진다. 토큰·비용은 로그에 없다 — 트레이스에 있다.

- `app` 로거만 JSON으로 바꾼다. uvicorn의 기동 메시지·트레이스백은 텍스트 그대로 → 거를 때 `jq -R 'fromjson?'`.
- uvicorn의 접속 로그는 끈다 — 같은 내용이 이 한 줄에 더 많이 들어 있다.
"""

import logging
import sys
import time

from pythonjsonlogger.json import JsonFormatter

logger = logging.getLogger("app")


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(message)s", json_ensure_ascii=False))
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 루트 로거로 올려 보내지 않는다 — 같은 줄이 두 번 찍히지 않게
    logging.getLogger("uvicorn.access").disabled = True


class RequestLogMiddleware:
    """응답이 정말 끝난 뒤에 한 줄을 남긴다.

    Starlette 문서의 순수 ASGI 미들웨어 — send를 감싸서 응답을 지켜본다. FastAPI 문서의 `@app.middleware("http")`는
    응답을 '시작'할 때 돌아오므로, 스트림이면 몇 초짜리 요청이 몇 ms로 찍힌다.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/healthz":  # 헬스체크는 10초마다 온다 — 로그를 덮지 않게
            await self.app(scope, receive, send)
            return

        status = 500  # 응답을 시작하기 전에 예외가 나면 그대로 500이 된다 (그 응답은 이 미들웨어 바깥에서 만들어진다)
        completed = False  # 마지막 조각까지 보냈나 — 스트림 도중 브라우저가 떠나면 False로 남는다
        error = None
        # 타이머를 쓰는 이유: LangSmith는 에이전트 실행만 안다. 이건 HTTP 요청 전체 — 422처럼 에이전트까지 안 간 요청도 있다
        start = time.perf_counter()

        async def watch(message):
            nonlocal status, completed
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True
            await send(message)

        try:
            await self.app(scope, receive, watch)
        except Exception as exc:
            error = type(exc).__name__  # 트레이스백 줄에는 run_id가 없다 — 이 줄에서 어떤 요청이었는지 잇는다
            raise
        finally:
            state = scope.get("state", {})  # 엔드포인트의 request.state가 여기 쓴다
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "latency_ms": round((time.perf_counter() - start) * 1000),
                    "completed": completed,
                    "error": error,
                    "run_id": state.get("run_id"),
                    "session_id": state.get("session_id"),
                },
            )
