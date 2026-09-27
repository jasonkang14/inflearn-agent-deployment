"""수업용 데모 엔드포인트 (2.3) — "처음에 이렇게 짜기 쉽다" 버전을 보존한다.

2.1에서 처음 만든 /chat은 사실 `/demo/chat-blocking` 모양이었다. 문제는 2.2 끝에서 드러난다:
브라우저 창 2개로 동시에 질문하면 두 번째 창이 얼어붙는다.

- `async def` 안의 동기 `invoke()`는 **이벤트 루프 전체를 막는다**. FastAPI는 요청을 동시에
  받을 준비가 되어 있지만, 우리가 손으로 막아버린 것. 막힌 루프는 이미 끝난 응답도 내보내지 못한다.
- `def`로 선언하면 FastAPI가 스레드풀(기본 40)로 우회시켜 주지만 스레드 수에 묶인다.
- 근본 해법은 `await agent.ainvoke()` — routers/chat.py의 /chat.
"""

import time
import uuid

from fastapi import APIRouter, Request
from langchain_core.messages import HumanMessage

from app.schemas import ChatRequest

router = APIRouter(prefix="/demo", tags=["demo"])


@router.post("/chat-blocking")
async def chat_blocking(req: ChatRequest, request: Request):
    """2.1 원형: async def + 동기 invoke = 이벤트 루프 블로킹 (2.3의 '고장')."""
    agent = request.app.state.agent
    t0 = time.perf_counter()
    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"configurable": {"thread_id": str(uuid.uuid4())}},  # 3.1~: checkpointer가 있으면 thread_id 필수
    )
    return {
        "answer": result["messages"][-1].content,
        "latency_s": round(time.perf_counter() - t0, 3),
    }


@router.post("/chat-threadpool")
def chat_threadpool(req: ChatRequest, request: Request):
    """`def` 엔드포인트: FastAPI가 스레드풀에서 실행 → 루프는 안 막히지만 스레드 수(기본 40)에 묶인다."""
    agent = request.app.state.agent
    t0 = time.perf_counter()
    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"configurable": {"thread_id": str(uuid.uuid4())}},  # 3.1~: checkpointer가 있으면 thread_id 필수
    )
    return {
        "answer": result["messages"][-1].content,
        "latency_s": round(time.perf_counter() - t0, 3),
    }
