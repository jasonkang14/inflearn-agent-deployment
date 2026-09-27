"""챗 엔드포인트 (2.1) — 에이전트를 `POST /chat`으로 감싼다.

2.3: `await agent.ainvoke(...)` — LLM 응답을 기다리는 동안 이벤트 루프를 다른 요청에 넘긴다.
2.1의 원형(`async def` + 동기 `invoke`)은 `routers/demos.py`에 고장 재현용으로 보존한다.
4.1: `POST /chat/stream` — 같은 에이전트를 SSE로 흘려보낸다 (생성기는 app/streaming.py).
"""

import time
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from app.chat_service import close_dangling_tool_calls, pick_agent, run_config, sources_from, usage_from
from app.observability import WORKER_PID, current_request_id
from app.pricing import cost_usd as compute_cost
from app.schemas import ChatRequest, ChatResponse, ErrorResponse, MessageOut, SessionMessages
from app.streaming import event_stream

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """기동 시 조립해 둔 에이전트(app.state.agent)를 **비동기로** 호출한다 (2.3)."""
    session_id = req.session_id or str(uuid.uuid4())  # 3.1: 없으면 새 세션 발급
    usage_cb = UsageMetadataCallbackHandler()

    t0 = time.perf_counter()  # 7.2: 분류기 호출부터 잰다 — 라우팅의 지연·비용도 이 요청의 몫이다
    agent, model, difficulty = await pick_agent(request.app.state, req.message, [usage_cb])  # 7.2
    await close_dangling_tool_calls(agent, session_id)  # 4.2: 스트림이 도구 단계에서 끊겨 남은 호출을 닫는다
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=req.message)]},
        run_config(session_id, usage_cb),
    )
    latency = time.perf_counter() - t0

    messages = result["messages"]
    usage = usage_from(usage_cb)
    resp = ChatResponse(
        answer=messages[-1].content,
        session_id=session_id,
        sources=sources_from(messages),
        usage=usage,
        cost_usd=compute_cost(usage_cb.usage_metadata),
        latency_s=round(latency, 3),
        model=model,
        request_id=current_request_id(),
        worker_pid=WORKER_PID,
        difficulty=difficulty,
    )
    # 6.1: 요청별 지표를 access 로그 한 줄에 실어 보낸다 (미들웨어가 합친다)
    request.state.log_fields = {
        "session_id": session_id,
        "model": resp.model,
        "difficulty": difficulty,
        "cost_usd": resp.cost_usd,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "sources": resp.sources,
    }
    return resp


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """4.1: SSE 토큰 스트리밍. `?raw=1`이면 노드 필터 없이(도구 내부 LLM 출력까지) 흘린다 — 수업 시연용."""
    usage_cb, t0 = UsageMetadataCallbackHandler(), time.perf_counter()  # 7.2: 분류기 호출도 이 요청의 비용·지연
    agent, model, difficulty = await pick_agent(request.app.state, req.message, [usage_cb])  # 7.2
    session_id = req.session_id or str(uuid.uuid4())
    node_filter = request.query_params.get("raw") != "1"
    return StreamingResponse(
        event_stream(
            agent, req.message, session_id, node_filter=node_filter, model=model, difficulty=difficulty, usage_cb=usage_cb, t0=t0
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/sessions/{session_id}/messages", response_model=SessionMessages)
async def session_messages(session_id: str, request: Request) -> SessionMessages:
    """3.2: 클라이언트가 새로고침해도 대화를 복원할 수 있게 기록을 내려준다.

    체크포인터에 쌓인 상태에서 사용자/어시스턴트 발화만 추려 반환한다
    (도구 호출·도구 결과는 내부 기록이므로 제외). 모르는 세션은 빈 목록.
    """
    agent = request.app.state.agent
    state = await agent.aget_state({"configurable": {"thread_id": session_id}})
    messages = state.values.get("messages", []) if state.values else []
    history: list[MessageOut] = []
    for m in messages:
        if m.type == "human":
            history.append(MessageOut(role="user", content=str(m.content)))
        elif m.type == "ai" and m.content and not getattr(m, "tool_calls", None):
            history.append(MessageOut(role="assistant", content=str(m.content)))
    return SessionMessages(session_id=session_id, messages=history)
