"""챗 엔드포인트 (fastapi-server ~ react-client) — 에이전트를 `POST /chat`으로 감싼다."""

import uuid

from fastapi import APIRouter, Request
from langchain_core.messages import HumanMessage

from app.schemas import ChatRequest, ChatResponse

router = APIRouter()


# fastapi-server는 def + invoke였다(FastAPI가 스레드풀에서 돌린다). 그런데 기다리는 요청마다 스레드를 하나씩 붙잡아서
# 프로세스당 동시 처리가 스레드 수(anyio 기본 40)로 묶인다 — 60명 동시: 40명 ~9초, 나머지 20명은 ~22초까지.
# FastAPI 문서(async): await를 지원하는 라이브러리면 async def 안에서 await로 부른다 — LangChain은 ainvoke를 준다.
# 기다리는 모든 단계가 await해야 한다 → 도구도 async(app/agent.py). async def 안에서 동기 invoke를 부르면 서버 전체가 멈춘다.
@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """첫 엔드포인트. 기동 시 조립해 둔 에이전트(app.state.agent)를 호출한다."""
    agent = request.app.state.agent
    run_id = uuid.uuid4()  # 이 요청의 LangSmith 트레이스 id — 토큰·비용·지연은 LangSmith가 이 런에서 계산한다

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"run_id": run_id},
    )

    return ChatResponse(answer=result["messages"][-1].text, run_id=run_id)
