"""/chat 과 /chat/stream 이 공유하는 조립 헬퍼.

2.1에서 라우터 안에 만들었던 함수들을 4.1에서 여기로 옮겼다 — 스트림 생성기(app/streaming.py)도
같은 헬퍼가 필요한데, 라우터 모듈을 서로 import하면 순환이 생기기 때문.
"""

import re

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.observability import current_request_id
from app.schemas import Usage


SOURCE_RE = re.compile(r"['\"]source['\"]:\s*['\"]([a-z_]+)['\"]")


def sources_from(messages) -> list[str]:
    """이번 턴(마지막 사용자 메시지 이후)에 **실제로 회수된 청크**의 문서(source) 목록.

    9.1에서 정의를 바꿨다. 처음(2.1)에는 "에이전트가 고른 문서"(check_faq Yes → FAQ, get_document_name의 출력)로
    셌는데, 그것은 검색 결과가 아니라 **라우팅 결정**이다. 검색 방식이 바뀌면 답은 맞는데 recall만 움직이는
    착시가 생긴다. 그래서 도구가 돌려준 Document 메타데이터의 source를 읽는다 — recall이 "무엇을 세는지"를 먼저
    못 박아야 최적화의 결론이 뒤집히지 않는다. (메타데이터를 못 읽은 경우에만 옛 정의로 폴백)
    """
    last_human = max((i for i, m in enumerate(messages) if m.type == "human"), default=-1)
    turn = messages[last_human + 1 :]
    srcs: list[str] = []
    for m in turn:
        if m.type == "tool":
            for name in SOURCE_RE.findall(str(getattr(m, "content", ""))):
                if name not in srcs:
                    srcs.append(name)
    if srcs:
        return srcs
    for m in turn:  # 폴백: 라우팅 결정
        name = getattr(m, "name", None)
        content = str(getattr(m, "content", ""))
        if name == "check_faq" and ("'is_in_faq': True" in content or '"is_in_faq": true' in content):
            srcs.append("employee_benefits_and_welfare_faq")
        elif name == "get_document_name":
            srcs.append(content.strip())
    return list(dict.fromkeys(srcs))


def run_config(session_id: str, usage_cb: UsageMetadataCallbackHandler) -> dict:
    """checkpointer는 `thread_id`로 대화를 구분한다 (3.1). 같은 id = 같은 대화.

    6.1: 트레이스에 이름(run_name="chat")과 request_id/session_id 메타데이터를 실어
    로그 ↔ 트레이스를 이어 붙인다. 이름이 있어야 9.4에서 "서비스 요청만" 골라낼 수 있다.
    """
    return {
        "configurable": {"thread_id": session_id},
        "callbacks": [usage_cb],
        "run_name": "chat",
        "metadata": {"request_id": current_request_id(), "session_id": session_id},
        "tags": ["service"],
    }


async def close_dangling_tool_calls(agent, session_id: str) -> int:
    """4.2: 도구 단계 도중 끊긴 턴을 닫는다 — 결과가 없는 도구 호출마다 '중단됨' 결과를 채운다.

    스트림을 받던 클라이언트가 끊기면(새로고침·탭 닫기) 그래프 실행이 취소된다. 그때 model 단계가 만든
    도구 호출(AIMessage.tool_calls)은 이미 저장됐는데, tools 단계의 결과(ToolMessage)는 저장되지 않는다.
    OpenAI는 도구 호출마다 결과를 요구하므로 그대로 두면 이 세션은 다음 턴부터 매번 400 → 500이 된다.
    끊김은 서버가 막을 수 없다 → 다음 턴을 시작하기 전에 마지막 메시지를 보고 고친다.
    """
    config = {"configurable": {"thread_id": session_id}}
    state = await agent.aget_state(config)
    messages = state.values.get("messages", []) if state.values else []
    last = messages[-1] if messages else None
    if last is None or last.type != "ai" or not last.tool_calls:
        return 0
    closing = [
        ToolMessage(content="(연결이 끊겨 도구 실행이 중단됐습니다)", tool_call_id=tc["id"], name=tc["name"])
        for tc in last.tool_calls
    ]
    await agent.aupdate_state(config, {"messages": closing}, as_node="tools")
    return len(closing)


def usage_from(cb: UsageMetadataCallbackHandler) -> Usage:
    inp = out = cached = 0
    for usage in cb.usage_metadata.values():
        inp += usage.get("input_tokens", 0)
        out += usage.get("output_tokens", 0)
        cached += (usage.get("input_token_details") or {}).get("cache_read", 0)
    return Usage(input_tokens=inp, output_tokens=out, cache_read_tokens=cached, models=sorted(cb.usage_metadata))


async def pick_agent(state, message: str, callbacks=None):
    """7.2: 라우팅이 켜져 있으면 난이도를 분류해 에이전트를 고른다 → (agent, model, difficulty).

    callbacks: 그 요청의 usage 콜백 — 분류기(mini 1회)의 토큰도 응답의 usage·cost_usd에 들어간다.
    """
    settings = state.settings
    if getattr(state, "classify", None):
        level = await state.classify(message, callbacks)
        if level == "simple":
            return state.mini_agent, settings.small_llm_model, level
        return state.agent, settings.llm_model, level
    return state.agent, settings.llm_model, None


async def is_first_turn(agent, session_id: str) -> bool:
    """8.1: 세션의 **첫 질문**인가? (맥락 없는 질문만 시맨틱 캐시 대상)

    '세션 없는 요청만 캐시'로 정의하면 session_id를 미리 만들어 보내는 클라이언트는 첫 질문도 캐시를 못 쓴다
    (이 강의의 브라우저는 첫 질문에 id 없이 보낸다). 그래서 "대화 기록이 비어 있는가"로 판정한다 (DB 왕복 1회).
    """
    state = await agent.aget_state({"configurable": {"thread_id": session_id}})
    return not (state.values or {}).get("messages")


async def remember_cached_turn(agent, session_id: str, question: str, answer: str) -> None:
    """8.1: 캐시로 답했더라도 세션에는 대화를 남긴다 — 안 그러면 후속 질문이 맥락을 잃는다 (3장 × 8.1 상호작용)."""
    await agent.aupdate_state(
        {"configurable": {"thread_id": session_id}},
        {"messages": [HumanMessage(content=question), AIMessage(content=answer)]},
    )


def answered_by(messages, configured_model: str) -> str:
    """10.1: 실제로 답한 모델명. 관측 지표는 '설정'이 아니라 '실제'를 실어야 한다 —
    폴백이 백업 모델로 답했는데 응답에 주 모델 이름이 나가면 장애가 있었다는 사실이 지표에서 사라진다."""
    for m in reversed(messages):
        if m.type == "ai":
            name = (getattr(m, "response_metadata", None) or {}).get("model_name")
            if name:
                return name
    return configured_model
