"""요청이 하나 끝날 때마다 JSON 로그를 한 줄씩 남긴다 (3.3).

run_id는 응답 본문과 LangSmith 트레이스에도 똑같이 들어 있다. 로그에서 run_id를 찾아 트레이스를 열면
질문, 답, 비용까지 다 볼 수 있으니 그런 내용은 로그에 따로 적지 않는다.

FastAPI에는 요청 로그 기능이 없고, uvicorn 접속 로그에는 걸린 시간도 run_id도 없다. 그래서 직접 만들고 접속 로그는 끈다.
uvicorn 기동 메시지와 트레이스백은 일반 텍스트로 나오니, JSON 줄만 보고 싶으면 `jq -R 'fromjson?'`로 거른다.
"""

import logging
import sys
import time

from pythonjsonlogger.json import JsonFormatter  # 기본 logging 모듈로는 JSON 형식을 만들 수 없어서 쓴다

# 로거는 이름에 찍힌 점(.)으로 부모 자식이 갈린다. "app.routers.chat"의 부모는 "app"이고, 그 위가 루트 로거다.
# 로그는 자기 로거에서 찍히고 나서 부모 쪽으로도 전달된다.
logger = logging.getLogger("app")


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)  # stdout으로 내보내면 docker compose logs에서 모아 볼 수 있다
    # 시간, 레벨, 메시지에 extra=로 넘긴 값까지 JSON 키로 들어간다. ensure_ascii=False는 한글이 \uXXXX로 바뀌지 않게 한다
    handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(message)s", json_ensure_ascii=False))
    logger.handlers = [handler]  # 덧붙이지 않고 통째로 바꿔야 두 번 불려도 같은 줄이 겹쳐 찍히지 않는다
    logger.setLevel(logging.INFO)  # 따로 안 정하면 루트의 WARNING을 물려받아서 logger.info가 그냥 버려진다
    logger.propagate = False  # 루트로 넘기지 않는다. 누가 basicConfig로 루트에 핸들러를 달면 같은 줄이 두 번 찍히기 때문이다
    logging.getLogger("uvicorn.access").disabled = True  # 접속 로그만 끈다. 기동 메시지와 에러(uvicorn.error)는 그대로 나온다


class RequestLogMiddleware:
    """응답을 끝까지 다 보낸 뒤에 로그를 한 줄 남긴다.

    FastAPI 문서에 나오는 `@app.middleware("http")`는 응답을 '보내기 시작할 때' 끝나 버린다. 스트림이면 10초 걸린 요청이 몇 ms로 찍힌다.
    그래서 응답을 내보내는 함수(send)를 직접 감싸서 마지막 조각이 나갈 때까지 지켜본다. Starlette 문서의 순수 ASGI 미들웨어 방식이다.
    """

    def __init__(self, app):
        self.app = app  # 안쪽 앱. 다음 미들웨어일 수도 있고 엔드포인트일 수도 있다

    async def __call__(self, scope, receive, send):
        # lifespan(기동·종료)과 웹소켓은 손대지 않고 넘긴다. 헬스체크는 10초마다 들어와서 남기면 로그가 묻힌다
        if scope["type"] != "http" or scope["path"] == "/healthz":
            await self.app(scope, receive, send)
            return

        status = 500  # 응답을 시작하기도 전에 예외가 나면 실제 응답도 500이다. 그 500은 바깥에서 Starlette가 만든다
        completed = False  # 마지막 조각까지 보냈는지. 스트림 중간에 사용자가 나가면 False로 남는다
        error = None
        # LangSmith는 에이전트가 돈 시간만 안다. 여기서는 요청 전체를 재고, 422처럼 에이전트까지 못 간 요청도 잰다
        start = time.perf_counter()

        async def watch(message):  # 앱한테 진짜 send 대신 이 함수를 넘긴다. 메시지를 확인하고 나서 그대로 보낸다
            nonlocal status, completed  # 바깥 변수에 값을 넣으려면 있어야 한다
            if message["type"] == "http.response.start":  # 응답의 첫 메시지. 여기에 상태 코드가 있다
                status = message["status"]
            # 본문은 조각조각 나눠서 보낸다. more_body=True면 "뒤에 더 있다"는 뜻이고, 이 값이 없으면 마지막 조각이다
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True
            await send(message)

        try:
            await self.app(scope, receive, watch)  # 스트림이면 마지막 조각을 보낼 때까지 여기서 기다린다
        except Exception as exc:
            error = type(exc).__name__  # 트레이스백에는 run_id가 안 찍혀서, 이 줄을 보고 어느 요청에서 났는지 찾는다
            raise  # 예외를 삼키지 않고 다시 던져야 500 응답과 트레이스백이 평소처럼 나온다
        finally:  # 성공하든 예외가 나든 요청 하나에 꼭 한 줄 남긴다
            state = scope.get("state", {})  # 엔드포인트가 request.state.run_id에 넣은 값이 여기 있다. 422나 404면 비어 있어서 null로 찍힌다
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
