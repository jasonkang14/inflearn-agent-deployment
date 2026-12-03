"""FastAPI 앱 조립 (fastapi-server부터).

실행 (이 폴더 `server/`에서 — uvicorn이 현재 폴더의 app 패키지를 찾는다):
    uv run uvicorn app.main:app
"""

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.agent import create_inhouse_agent
from app.cache import build_cache
from app.config import ROOT, Settings
from app.observability import RequestLogMiddleware, setup_logging
from app.routers import chat, feedback

load_dotenv(ROOT / ".env")  # .env → os.environ은 여기 한 곳(Docker에선 compose env_file) — Settings·OpenAI·LangSmith가 모두 os.environ을 읽는다

setup_logging()  # tracing-baseline: 요청마다 JSON 한 줄

settings = Settings()  # 환경 변수만 읽는다(자원은 안 만든다) — CORS 오리진이 앱을 만들 때 필요해서 모듈에서 한 번


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 기동 시 한 번만 에이전트를 조립한다 — import 시점이 아니라 기동 시점에, 요청마다가 아니라 한 번."""
    # conversation-memory: 대화 기록은 프로세스 밖 Postgres에 산다 → 서버를 재시작해도, 프로세스가 여러 개여도 같은 기록을 본다.
    # (InMemorySaver는 이 프로세스의 dict였다 — 재시작하면 사라졌다.) 연결은 앱 수명과 함께 열고 닫는다.
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await checkpointer.setup()  # 테이블이 없으면 만든다(있으면 그대로) — 문서: 처음 쓸 때 반드시 부른다
        # redis-cache: 캐시도 여기서 한 번 연다. 찾는 쪽(에이전트)과 넣고 지우는 쪽(routers/feedback.py)이 같은 캐시를 쓴다
        app.state.cache = build_cache(settings) if settings.semantic_cache else None
        app.state.agent = create_inhouse_agent(settings, checkpointer=checkpointer, cache=app.state.cache)
        app.state.prompt = settings.system_prompt_file or "default"  # online-eval: 어느 지시문으로 답했는지 트레이스에 적는다 (routers/chat.py)
        yield


app = FastAPI(title="사내 문서 Q&A 에이전트", lifespan=lifespan)

# 클라이언트(react-client)는 다른 오리진(:5173)이고 JSON을 POST한다 → 브라우저가 먼저 OPTIONS(프리플라이트)로 묻는다.
# 미들웨어가 허락하면 200 + Access-Control-Allow-Origin, 목록에 없는 오리진·메서드면 400 → 어느 쪽이든 브라우저는 그 답을 보고 POST를 보낼지 정한다.
# (미들웨어가 없으면 OPTIONS를 처리할 곳이 없어 405. Content-Type 헤더는 Starlette가 기본으로 허용하고, 메서드는 기본이 GET뿐이라 POST를 적는다)
# conversation-memory: 대화 기록 조회(GET /sessions/...)가 생겨서 GET도 적는다
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"])
app.add_middleware(RequestLogMiddleware)  # tracing-baseline: 나중에 더한 미들웨어가 바깥이다 → CORS가 막은 요청도 로그에 남는다


# 에러 응답은 FastAPI 기본값 그대로 둔다: 검증 실패 422 {"detail": [...]} · 없는 경로 404 {"detail": "Not Found"} ·
# 처리 못 한 예외 500 "Internal Server Error"(내부 정보는 응답에 싣지 않고, 트레이스백은 서버 로그에 남는다)
app.include_router(chat.router)
app.include_router(feedback.router)  # redis-cache


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """docker-image: Dockerfile의 HEALTHCHECK가 부른다. uvicorn은 lifespan이 끝나야 요청을 받으므로, 200이면 기동이 끝난 것이다."""
    return {"status": "ok"}
