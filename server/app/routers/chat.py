"""챗 엔드포인트 (fastapi-server) — 에이전트를 `POST /chat`으로 감싼다."""

import uuid

from fastapi import APIRouter, Request
from langchain_core.messages import HumanMessage

from app.schemas import ChatRequest, ChatResponse

router = APIRouter()


# FastAPI 문서(async): await로 부르지 않는 호출(agent.invoke)은 그냥 def로 둔다 → FastAPI가 스레드풀에서 돌려서
# 서버(이벤트 루프)를 막지 않고, 여러 명이 동시에 불러도 된다. 몇 명까지인지, 왜 더 가는지는 react-client에서.
@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """첫 엔드포인트. 기동 시 조립해 둔 에이전트(app.state.agent)를 호출한다."""
    agent = request.app.state.agent
    run_id = uuid.uuid4()  # 이 요청의 LangSmith 트레이스 id — 토큰·비용·지연은 LangSmith가 이 런에서 계산한다

    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"run_id": run_id},
    )

    return ChatResponse(answer=result["messages"][-1].text, run_id=run_id)
