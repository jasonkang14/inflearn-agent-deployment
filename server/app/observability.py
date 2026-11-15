"""요청이 하나 끝날 때마다 JSON 로그를 한 줄씩 남긴다 (3.3).

run_id는 응답 본문과 LangSmith 트레이스에도 똑같이 들어 있다. 로그에서 run_id를 찾아 트레이스를 열면
질문, 답, 비용까지 다 볼 수 있으니 그런 내용은 로그에 따로 적지 않는다.

FastAPI에는 요청 로그 기능이 없고, uvicorn 접속 로그에는 걸린 시간도 run_id도 없다. 그래서 직접 만들고 접속 로그는 끈다.
uvicorn 기동 메시지와 트레이스백은 일반 텍스트로 나오니, JSON 줄만 보고 싶으면 `jq -R 'fromjson?'`로 거른다.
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
    logger.propagate = False
    logging.getLogger("uvicorn.access").disabled = True


class RequestLogMiddleware:
    """응답을 끝까지 다 보낸 뒤에 로그를 한 줄 남긴다.

    FastAPI 문서에 나오는 `@app.middleware("http")`는 응답을 '보내기 시작할 때' 끝나 버린다. 스트림이면 10초 걸린 요청이 몇 ms로 찍힌다.
    그래서 응답을 내보내는 함수(send)를 직접 감싸서 마지막 조각이 나갈 때까지 지켜본다. Starlette 문서의 순수 ASGI 미들웨어 방식이다.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/healthz":
            await self.app(scope, receive, send)
            return

        status = 500
        completed = False
        error = None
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
            error = type(exc).__name__
            raise
        finally:
            state = scope.get("state", {})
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
