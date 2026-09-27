"""SSE 스트리밍 (4.1 토큰 · 4.2 진행 이벤트 · 8.1 캐시 적중 스트림) — 토큰이 생기는 즉시, 도구 호출은 시작·완료 순간에 흘려보낸다.

와이어 포맷 (text/event-stream): 프레임마다 `data: <json>\\n\\n`, JSON의 `type`이 이벤트 종류.
    {"type": "session", "session_id": "..."}
    {"type": "token",   "content": "연차", "node": "model"}
    {"type": "tool_start", "name": "check_faq", "t": 1.1}          # 4.2: 모델이 도구 호출을 만들기 시작한 순간
    {"type": "tool_end",   "name": "check_faq", "t": 2.3}          # 4.2: 도구 실행이 끝난 순간
    {"type": "done",    "session_id": ..., "sources": [...], "usage": {...}, "cost_usd": ..., "latency_s": ...}
    {"type": "error",   "error_type": "RateLimitError", "message": "..."}   # 10.1: 스트림 도중 실패도 이벤트로 (연결만 끊지 않는다)

주의(수업 포인트): `stream_mode="messages"`는 그래프 안에서 도는 **모든** LLM 호출의 출력을 흘린다 —
check_faq의 'Yes'/'No', get_document_name의 문서명까지 사용자 화면에 토큰으로 찍힌다.
`langgraph_node == "model"`인 청크만 보내야 한다. `node_filter=False`(`?raw=1`)는 그 고장을 보여주는 스위치.

저장은 따로 하지 않는다 — checkpointer가 그래프 실행과 함께 상태를 저장하므로,
스트림이 끝나면 대화 기록도 이미 완성돼 있다 (3장의 세션이 그대로 이어진다).
끊김(4.2): 도구 단계 도중 클라이언트가 끊으면 실행이 취소돼 '결과 없는 도구 호출'이 기록에 남는다 →
다음 턴을 시작하기 전에 `close_dangling_tool_calls`(app/chat_service.py)가 닫는다.
"""

import json
import time
from typing import AsyncIterator

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from app.chat_service import answered_by, close_dangling_tool_calls, run_config, sources_from, usage_from
from app.observability import WORKER_PID, current_request_id
from app.pricing import cost_usd as compute_cost


def sse(data: dict) -> str:
    """Server-Sent Events 와이어 포맷: `data: <json>\\n\\n`"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def cached_stream(hit: dict, session_id: str, latency_s: float = 0.0) -> AsyncIterator[str]:
    """8.1: 캐시 적중 응답 — 토큰 1개(완성 답변) + done. 클라이언트는 일반 스트림과 같은 코드로 처리한다."""
    yield sse({"type": "session", "session_id": session_id})
    yield sse({"type": "token", "content": hit["answer"], "node": "cache"})
    yield sse(
        {
            "type": "done",
            "session_id": session_id,
            "sources": hit["sources"],
            "usage": {},
            "cost_usd": 0.0,
            "latency_s": latency_s,  # 적중도 공짜 시간은 아니다 — 임베딩 1회 + Redis 조회 + 세션 기록
            "request_id": current_request_id(),
            "worker_pid": WORKER_PID,
            "model": "cache",
            "difficulty": None,
            "cache_hit": True,
            "cache_similarity": hit["similarity"],
        }
    )


async def event_stream(
    agent,
    message: str,
    session_id: str,
    *,
    node_filter: bool = True,
    model: str | None = None,
    difficulty: str | None = None,
    usage_cb: UsageMetadataCallbackHandler | None = None,
    t0: float | None = None,
    on_done=None,
) -> AsyncIterator[str]:
    usage_cb = usage_cb or UsageMetadataCallbackHandler()  # 7.2: 라우터가 분류기 호출부터 모은 usage·시각을 이어 받는다
    config = run_config(session_id, usage_cb)
    t0 = t0 or time.perf_counter()

    yield sse({"type": "session", "session_id": session_id})
    try:
        await close_dangling_tool_calls(agent, session_id)  # 4.2 · 10.1: try 안으로 — 여기서 DB가 실패해도 빈 200이 아니라 error 이벤트
        async for frame in _run(
            agent, message, session_id, config, usage_cb, t0, node_filter=node_filter, model=model, difficulty=difficulty, on_done=on_done
        ):
            yield frame
    except Exception as exc:  # 10.1: 스트림 도중 에러도 이벤트로 전달한다 — 클라이언트가 '침묵 후 끊김'이 아니라 이유를 본다
        yield sse({"type": "error", "error_type": type(exc).__name__, "message": str(exc)[:200]})


async def _run(agent, message, session_id, config, usage_cb, t0, *, node_filter, model, difficulty, on_done) -> AsyncIterator[str]:
    seen_tool_calls: set[str] = set()
    # 4.2: "messages"(토큰) + "updates"(노드 완료) 두 스트림을 함께 받는다
    async for mode, payload in agent.astream(
        {"messages": [HumanMessage(content=message)]}, config, stream_mode=["messages", "updates"]
    ):
        if mode == "messages":
            chunk, meta = payload
            # 도구 호출 시작 = 모델이 tool_call 청크를 만들기 시작하는 순간 (도구가 실제로 돌기 전이라 가장 빠른 신호)
            for tc in getattr(chunk, "tool_call_chunks", None) or []:
                name, call_id = tc.get("name"), tc.get("id")
                if name and call_id and call_id not in seen_tool_calls:
                    seen_tool_calls.add(call_id)
                    yield sse({"type": "tool_start", "name": name, "t": round(time.perf_counter() - t0, 2)})
            node = meta.get("langgraph_node")
            if node_filter and node != "model":
                continue  # 도구 안에서 도는 LLM(check_faq의 Yes/No 등)의 출력은 사용자에게 보내지 않는다
            if isinstance(chunk.content, str) and chunk.content:
                yield sse({"type": "token", "content": chunk.content, "node": node})
        elif mode == "updates" and "tools" in payload:
            for m in (payload["tools"] or {}).get("messages", []):  # 도구 실행 완료
                yield sse({"type": "tool_end", "name": getattr(m, "name", ""), "t": round(time.perf_counter() - t0, 2)})

    state = await agent.aget_state(config)
    messages = state.values.get("messages", [])
    if on_done is not None and messages:  # 8.1: 미스였던 첫 질문의 답을 캐시에 적재
        await on_done(messages[-1].content, sources_from(messages))
    yield sse(
        {
            "type": "done",
            "session_id": session_id,
            "sources": sources_from(messages),
            "usage": usage_from(usage_cb).model_dump(),
            "cost_usd": compute_cost(usage_cb.usage_metadata),
            "latency_s": round(time.perf_counter() - t0, 3),
            "request_id": current_request_id(),  # 6.1
            "worker_pid": WORKER_PID,
            "model": answered_by(messages, model),  # 7.2 · 10.1: 실제로 답한 모델
            "difficulty": difficulty,
            "cache_hit": False,  # 8.1
        }
    )
