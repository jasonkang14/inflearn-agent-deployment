"""챗 엔드포인트 (2.1) — 에이전트를 `POST /chat`으로 감싼다.

2.3: `await agent.ainvoke(...)` — LLM 응답을 기다리는 동안 이벤트 루프를 다른 요청에 넘긴다.
2.1의 원형(`async def` + 동기 `invoke`)은 `routers/demos.py`에 고장 재현용으로 보존한다.
"""

import time
import uuid

from fastapi import APIRouter, Request
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from app.pricing import cost_usd as compute_cost
from app.schemas import ChatRequest, ChatResponse, ErrorResponse, Usage

router = APIRouter()


def sources_from(messages) -> list[str]:
    """이번 턴(마지막 사용자 메시지 이후)의 도구 기록에서 사용 문서를 추출."""
    last_human = max(
        (i for i, m in enumerate(messages) if m.type == "human"), default=-1
    )
    srcs: list[str] = []
    for m in messages[last_human + 1 :]:
        name = getattr(m, "name", None)
        content = str(getattr(m, "content", ""))
        if name == "check_faq" and (
            "'is_in_faq': True" in content or '"is_in_faq": true' in content
        ):
            srcs.append("employee_benefits_and_welfare_faq")
        elif name == "get_document_name":
            srcs.append(content.strip())
    return list(dict.fromkeys(srcs))


def run_config(session_id: str, usage_cb: UsageMetadataCallbackHandler) -> dict:
    """checkpointer는 `thread_id`로 대화를 구분한다 (3.1). 같은 id = 같은 대화."""
    return {"configurable": {"thread_id": session_id}, "callbacks": [usage_cb]}


def usage_from(cb: UsageMetadataCallbackHandler) -> Usage:
    inp = out = cached = 0
    for usage in cb.usage_metadata.values():
        inp += usage.get("input_tokens", 0)
        out += usage.get("output_tokens", 0)
        cached += (usage.get("input_token_details") or {}).get("cache_read", 0)
    return Usage(input_tokens=inp, output_tokens=out, cache_read_tokens=cached)


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """기동 시 조립해 둔 에이전트(app.state.agent)를 **비동기로** 호출한다 (2.3)."""
    agent = request.app.state.agent
    settings = request.app.state.settings
    session_id = req.session_id or str(uuid.uuid4())  # 3.1: 없으면 새 세션 발급
    usage_cb = UsageMetadataCallbackHandler()

    t0 = time.perf_counter()
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=req.message)]},
        run_config(session_id, usage_cb),
    )
    latency = time.perf_counter() - t0

    messages = result["messages"]
    return ChatResponse(
        answer=messages[-1].content,
        session_id=session_id,
        sources=sources_from(messages),
        usage=usage_from(usage_cb),
        cost_usd=compute_cost(usage_cb.usage_metadata),
        latency_s=round(latency, 3),
        model=settings.llm_model,
    )
