"""요청마다 JSON 로그 한 줄 (3.3).

run_id는 응답 본문 · LangSmith 트레이스에도 있다 → 로그에서 찾은 run_id로 트레이스를 열면 질문 · 답 · 비용이 보인다.
그래서 그런 건 로그에 다시 적지 않는다.

FastAPI에는 요청 로그가 없고, uvicorn 접속 로그는 걸린 시간 · run_id가 없다 → 직접 만들고 접속 로그는 끈다.
uvicorn 기동 메시지 · 트레이스백은 일반 글자 그대로 → JSON 줄만 고를 때 `jq -R 'fromjson?'`.
"""

import logging
import sys
import time

from pythonjsonlogger.json import JsonFormatter  # 기본 logging에는 JSON 포매터가 없다

# 로거는 이름의 점(.)으로 부모가 정해진다: "app.routers.chat" → "app" → 루트 로거(맨 위).
# 로그는 자기 로거에서 찍힌 뒤 부모로도 올라간다.
logger = logging.getLogger("app")


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)  # stdout에 쓴다 — docker compose logs가 모아 준다
    # 시간 · 레벨 · 메시지 + extra=로 넘긴 값이 JSON 키가 된다. ensure_ascii=False: 한글을 \uXXXX로 바꾸지 않는다
    handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(message)s", json_ensure_ascii=False))
    logger.handlers = [handler]  # 덧붙이지 않고 바꾼다 — 두 번 불려도 줄이 겹치지 않게
    logger.setLevel(logging.INFO)  # 안 정하면 루트의 WARNING을 물려받아 logger.info가 버려진다
    logger.propagate = False  # 루트로 안 올려 보낸다 — 누가 루트에 핸들러를 달면(basicConfig) 같은 줄이 두 번 찍힌다
    logging.getLogger("uvicorn.access").disabled = True  # 접속 로그를 끈다. 기동 메시지 · 에러(uvicorn.error)는 그대로


class RequestLogMiddleware:
    """응답을 끝까지 보낸 뒤에 한 줄을 남긴다.

    FastAPI 문서의 `@app.middleware("http")`는 응답을 '시작'할 때 끝난다 → 스트림이면 10초짜리 요청이 몇 ms로 찍힌다.
    그래서 응답을 내보내는 함수(send)를 직접 감싸서, 마지막 조각이 나갈 때까지 지켜본다 (Starlette 문서의 순수 ASGI 미들웨어).
    """

    def __init__(self, app):
        self.app = app  # 안쪽 앱(다음 미들웨어나 엔드포인트)

    async def __call__(self, scope, receive, send):
        # lifespan(기동 · 종료) · 웹소켓은 그대로 넘긴다. 헬스체크는 10초마다 온다 — 로그를 덮지 않게
        if scope["type"] != "http" or scope["path"] == "/healthz":
            await self.app(scope, receive, send)
            return

        status = 500  # 응답 시작 전에 예외가 나면 실제 응답도 500이다 (바깥의 Starlette가 만든다)
        completed = False  # 마지막 조각까지 보냈나 — 스트림 도중 사용자가 떠나면 False
        error = None
        # LangSmith는 에이전트 시간만 안다. 이건 요청 전체 — 422처럼 에이전트까지 안 간 요청도 잰다
        start = time.perf_counter()

        async def watch(message):  # 앱에 send 대신 넘긴다 — 보고 나서 그대로 보낸다
            nonlocal status, completed  # 바깥 변수에 대입하려면 필요하다
            if message["type"] == "http.response.start":  # 응답의 첫 메시지 — 상태 코드가 들어 있다
                status = message["status"]
            # 본문은 조각으로 나눠 보낸다. more_body=True는 "뒤에 조각이 더 있다" → 이 값이 없으면 마지막 조각
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True
            await send(message)

        try:
            await self.app(scope, receive, watch)  # 스트림이면 마지막 조각까지 여기서 기다린다
        except Exception as exc:
            error = type(exc).__name__  # 트레이스백 줄에는 run_id가 없다 — 이 줄에서 어떤 요청이었는지 잇는다
            raise  # 삼키지 않는다 — 500 응답 · 트레이스백은 평소대로
        finally:  # 성공이든 예외든 요청 하나에 한 줄
            state = scope.get("state", {})  # 엔드포인트의 request.state.run_id가 여기 있다. 422 · 404면 비어 있다 → null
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
