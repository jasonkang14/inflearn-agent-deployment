"""챗 엔드포인트 (2.1) — 에이전트를 `POST /chat`으로 감싼다."""

import uuid
from functools import reduce

from fastapi import APIRouter, Request
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.messages.ai import UsageMetadata, add_usage

from app.agent import FAQ_SOURCE
from app.schemas import ChatRequest, ChatResponse

router = APIRouter()


def sources_from(messages) -> list[str]:
    """이번 턴(마지막 사용자 메시지 이후)의 도구 기록에서 에이전트가 고른 문서를 추출.

    check_faq가 FAQ 청크를 artifact로 돌려줬으면 FAQ, 아니면 get_document_name이 고른 문서명.
    """
    last_human = max(
        (i for i, m in enumerate(messages) if m.type == "human"), default=-1
    )
    srcs: list[str] = []
    for m in messages[last_human + 1 :]:
        if m.type != "tool":
            continue
        if m.name == "check_faq" and m.artifact:
            srcs.append(FAQ_SOURCE)
        elif m.name == "get_document_name":
            srcs.append(str(m.content).strip())
    return list(dict.fromkeys(srcs))


def usage_from(cb: UsageMetadataCallbackHandler) -> UsageMetadata:
    """모델별로 모인 토큰을 하나로 합친다 — 합치는 규칙(input_token_details까지)은 LangChain의 add_usage."""
    return reduce(add_usage, cb.usage_metadata.values(), add_usage(None, None))


@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """첫 엔드포인트. 기동 시 조립해 둔 에이전트(app.state.agent)를 호출한다."""
    agent = request.app.state.agent
    settings = request.app.state.settings
    usage_cb = UsageMetadataCallbackHandler()
    run_id = uuid.uuid4()  # 이 요청의 LangSmith 트레이스 id — 비용·지연은 LangSmith가 이 런에서 계산한다

    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        {"callbacks": [usage_cb], "run_id": run_id},
    )

    messages = result["messages"]
    return ChatResponse(
        answer=messages[-1].text,
        sources=sources_from(messages),
        usage=usage_from(usage_cb),
        model=settings.llm_model,
        run_id=run_id,
    )
