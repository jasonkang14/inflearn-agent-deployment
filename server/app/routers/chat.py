"""챗 엔드포인트 (fastapi-server ~ conversation-memory) — 에이전트를 `POST /chat`으로 감싸고, 저장된 대화를 돌려준다."""

import uuid
from uuid import UUID

from fastapi import APIRouter, Request
from langchain_core.messages import HumanMessage

from app.schemas import ChatRequest, ChatResponse, Message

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
    session_id = req.session_id or uuid.uuid4()  # conversation-memory: 처음 온 사람이면 새 대화를 연다

    # 보내는 건 여전히 이번 메시지 하나 — checkpointer가 thread_id로 지난 메시지를 불러와 앞에 붙이고, 끝나면 새 메시지를 저장한다
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"run_id": run_id, "configurable": {"thread_id": str(session_id)}},
    )

    return ChatResponse(answer=result["messages"][-1].text, session_id=session_id, run_id=run_id)


@router.get("/sessions/{session_id}/messages")
async def get_messages(session_id: UUID, request: Request) -> list[Message]:
    """저장된 대화 (conversation-memory) — 새로고침한 화면이 말풍선을 다시 그릴 수 있게. 모르는 id면 빈 목록."""
    state = await request.app.state.agent.aget_state({"configurable": {"thread_id": str(session_id)}})
    # 상태에는 도구 호출(ai + tool_calls)과 도구 결과(tool)도 들어 있다 → 사람 말과 도구를 안 부른 ai(최종 답)만 남긴다
    return [
        Message(role="user" if m.type == "human" else "assistant", content=m.text)
        for m in state.values.get("messages", [])
        if m.type == "human" or (m.type == "ai" and not m.tool_calls)
    ]
