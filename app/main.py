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
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import create_inhouse_agent
from app.config import get_settings
from app.retrieval import build_search, build_vector_store
from app.routers import chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 기동 시 한 번만 에이전트를 조립한다 — import 시점이 아니라 기동 시점에, 요청마다가 아니라 한 번."""
    settings = get_settings()
    app.state.settings = settings
    search = build_search(settings, build_vector_store(settings))
    app.state.agent = create_inhouse_agent(settings, search=search)
    yield


app = FastAPI(title="사내 문서 Q&A 에이전트", lifespan=lifespan)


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
async def internal_error(_: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": {"type": "internal_error", "message": f"{type(exc).__name__}: {exc}"}},
    )


app.include_router(chat.router)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}
