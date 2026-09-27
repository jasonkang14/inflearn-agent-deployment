"""/chat 과 /chat/stream 이 공유하는 조립 헬퍼.

2.1에서 라우터 안에 만들었던 함수들을 4.1에서 여기로 옮겼다 — 스트림 생성기(app/streaming.py)도
같은 헬퍼가 필요한데, 라우터 모듈을 서로 import하면 순환이 생기기 때문.
"""

from langchain_core.callbacks import UsageMetadataCallbackHandler

from app.schemas import Usage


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
