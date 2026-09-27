"""FastAPI 앱 조립 (2.1~).

실행:
    scripts/server.sh start     # = 저장소 루트에서 uv run uvicorn app.main:app (루트의 app 패키지를 찾는다 · --reload 없이)
"""

from dotenv import load_dotenv

from app.config import ROOT

load_dotenv(ROOT / ".env")  # .env → os.environ은 여기 한 곳(Docker에선 compose env_file) — Settings·OpenAI·LangSmith가 모두 os.environ을 읽는다

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import create_inhouse_agent
from app.caching import build_cache
from app.checkpoints import build_checkpointer
from app.config import get_settings
from app.observability import WORKER_PID, AccessLogMiddleware, setup_logging
from app.retrieval import build_search, build_vector_store
from app.routers import chat, demos

setup_logging()  # 6.1: JSON 한 줄 로그 (uvicorn access 로그 대체)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 기동 시 한 번만 에이전트를 조립한다 — import 시점이 아니라 기동 시점에, 요청마다가 아니라 한 번."""
    settings = get_settings()
    app.state.settings = settings
    # 3.1: checkpointer(대화 기록 저장소)는 앱 수명과 함께 열고 닫는다
    async with build_checkpointer(settings) as checkpointer:
        search = build_search(settings, build_vector_store(settings))
        app.state.agent = create_inhouse_agent(settings, checkpointer=checkpointer, search=search)
        # 7.2: 라우팅이 켜지면 mini 에이전트 + 난이도 분류기를 함께 준비한다.
        # 두 에이전트가 같은 checkpointer·검색 스택을 공유하므로 세션은 모델과 무관하게 이어진다.
        app.state.mini_agent = None
        app.state.classify = None
        if settings.routing:
            from app.routing import build_classifier

            app.state.mini_agent = create_inhouse_agent(
                settings, checkpointer=checkpointer, search=search, model=settings.small_llm_model
            )
            app.state.classify = build_classifier(settings)
        # 8.1: 시맨틱 캐시 — memory는 워커 안에, redis는 워커 밖(공유)에 산다
        app.state.semantic_cache = build_cache(settings)
        yield


# version은 5.2의 "--build 누락" 함정 확인용 — 코드를 고쳤는데 /healthz가 옛 버전을 말하면 이미지를 다시 빌드하지 않은 것
app = FastAPI(title="사내 문서 Q&A 에이전트", version="0.5.2", lifespan=lifespan)
app.add_middleware(AccessLogMiddleware)  # 6.1: 요청 ID 발급/에코 + 구조화 로그


# --- 에러 응답: 어떤 실패든 같은 모양의 JSON({"error": {...}})으로 내려준다 ---
@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": {"type": "validation_error", "message": "요청 형식이 올바르지 않습니다", "details": jsonable_encoder(exc.errors())}},
    )


@app.exception_handler(StarletteHTTPException)  # 404 등 라우팅 단계 예외까지 같은 봉투로
async def http_error(_: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"type": "http_error", "message": str(exc.detail)}},
    )


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception):
    # 6.1: 처리 안 된 예외의 500은 미들웨어 바깥(ServerErrorMiddleware)에서 만들어져 X-Request-ID가 안 붙는다 → 여기서 붙인다
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=500,
        content={"error": {"type": "internal_error", "message": f"{type(exc).__name__}: {exc}", "request_id": rid}},
        headers={"X-Request-ID": rid} if rid else None,
    )


app.include_router(chat.router)
app.include_router(demos.router)  # 2.3: 고장 재현용 /demo/chat-blocking · /demo/chat-threadpool


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "version": app.version, "pid": WORKER_PID}  # pid: 8.1 멀티 워커 데모에서 워커 구분


# 클라이언트(2.2): 한 파일짜리 HTML을 같은 오리진에서 정적 파일로 서빙한다 → CORS가 필요 없다.
# (클라이언트를 다른 호스트(:8080 등)에 두면 브라우저가 프리플라이트를 보내고 CORSMiddleware가 필요해진다)
# ⚠️ 반드시 라우트 등록 **뒤에** 마운트한다 — 먼저 마운트하면 "/"가 /chat까지 가로채 405가 난다.
app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")
