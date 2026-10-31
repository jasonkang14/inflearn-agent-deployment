"""FastAPI 앱 조립 (2.1~).

실행 (이 폴더 `2.1/`에서 — uvicorn이 현재 폴더의 app 패키지를 찾는다):
    uv run uvicorn app.main:app
"""

from dotenv import load_dotenv

from app.config import ROOT

load_dotenv(ROOT / ".env")  # .env → os.environ은 여기 한 곳(Docker에선 compose env_file) — Settings·OpenAI·LangSmith가 모두 os.environ을 읽는다

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent import create_inhouse_agent
from app.config import get_settings
from app.routers import chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 기동 시 한 번만 에이전트를 조립한다 — import 시점이 아니라 기동 시점에, 요청마다가 아니라 한 번."""
    settings = get_settings()
    app.state.settings = settings
    app.state.agent = create_inhouse_agent(settings)
    yield


app = FastAPI(title="사내 문서 Q&A 에이전트", lifespan=lifespan)


# 에러 응답은 FastAPI 기본값 그대로 둔다: 검증 실패 422 {"detail": [...]} · 없는 경로 404 {"detail": "Not Found"} ·
# 처리 못 한 예외 500 "Internal Server Error"(내부 정보는 응답에 싣지 않고, 트레이스백은 서버 로그에 남는다)
app.include_router(chat.router)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}
