"""SSE 스트리밍 (4.1) — 토큰이 생기는 즉시 흘려보낸다.

와이어 포맷 (text/event-stream): 프레임마다 `data: <json>\\n\\n`, JSON의 `type`이 이벤트 종류.
    {"type": "session", "session_id": "..."}
    {"type": "token",   "content": "연차", "node": "model"}
    {"type": "done",    "session_id": ..., "sources": [...], "usage": {...}, "cost_usd": ..., "latency_s": ...}

주의(수업 포인트): `stream_mode="messages"`는 그래프 안에서 도는 **모든** LLM 호출의 출력을 흘린다 —
check_faq의 'Yes'/'No', get_document_name의 문서명까지 사용자 화면에 토큰으로 찍힌다.
`langgraph_node == "model"`인 청크만 보내야 한다. `node_filter=False`(`?raw=1`)는 그 고장을 보여주는 스위치.

저장은 따로 하지 않는다 — checkpointer가 그래프 실행과 함께 상태를 저장하므로,
스트림이 끝나면 대화 기록도 이미 완성돼 있다 (3장의 세션이 그대로 이어진다).
"""

import json
import time
from typing import AsyncIterator

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from app.chat_service import run_config, sources_from, usage_from
from app.pricing import cost_usd as compute_cost


def sse(data: dict) -> str:
    """Server-Sent Events 와이어 포맷: `data: <json>\\n\\n`"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def event_stream(agent, message: str, session_id: str, *, node_filter: bool = True) -> AsyncIterator[str]:
    usage_cb = UsageMetadataCallbackHandler()
    config = run_config(session_id, usage_cb)
    t0 = time.perf_counter()

    yield sse({"type": "session", "session_id": session_id})
    async for chunk, meta in agent.astream(
        {"messages": [HumanMessage(content=message)]}, config, stream_mode="messages"
    ):
        node = meta.get("langgraph_node")
        if node_filter and node != "model":
            continue  # 도구 안에서 도는 LLM(check_faq의 Yes/No 등)의 출력은 사용자에게 보내지 않는다
        if isinstance(chunk.content, str) and chunk.content:
            yield sse({"type": "token", "content": chunk.content, "node": node})

    state = await agent.aget_state(config)
    messages = state.values.get("messages", [])
    yield sse(
        {
            "type": "done",
            "session_id": session_id,
            "sources": sources_from(messages),
            "usage": usage_from(usage_cb).model_dump(),
            "cost_usd": compute_cost(usage_cb.usage_metadata),
            "latency_s": round(time.perf_counter() - t0, 3),
        }
    )
