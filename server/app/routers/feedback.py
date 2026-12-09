"""답 평가 (redis-cache) — 시맨틱 캐시에 답이 들어가고 나가는 문.

👍를 받은 답만 캐시에 들어간다. 캐시에서 나온 답이 👎를 받으면 그 항목을 지운다.
로그인이 없어서 한 사람의 👍로 들어간다. 실서비스라면 여러 사람이 눌렀거나 담당자가 확인했을 때 넣는다.
"""

import logging

from fastapi import APIRouter, Request

from app.cache import CACHE_ERRORS
from app.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter()
logger = logging.getLogger("app.feedback")


def first_turn(messages: list) -> tuple[str, str] | None:
    """대화의 첫 질문과 그 답. 캐시는 첫 질문만 다룬다. 답이 아직 없으면 None."""
    if not messages or messages[0].type != "human":
        return None
    for message in messages[1:]:
        if message.type == "human":  # 답을 못 받고 다음 질문으로 넘어간 대화다
            return None
        if message.type == "ai" and not message.tool_calls and message.text:  # 도구를 안 부른 ai가 최종 답이다
            return messages[0].text, message.text
    return None


@router.post("/feedback")
async def feedback(req: FeedbackRequest, request: Request) -> FeedbackResponse:
    cache = request.app.state.cache  # 캐시를 끄고 띄웠으면 None이다
    result = "unchanged"
    if cache is not None:
        # 질문과 답은 요청에서 받지 않고 서버가 저장해 둔 대화에서 꺼낸다. 요청에서 받으면 아무나 아무 글을 모두의 캐시에 넣을 수 있다
        state = await request.app.state.agent.aget_state({"configurable": {"thread_id": str(req.session_id)}})
        turn = first_turn(state.values.get("messages", []))
        key = state.values.get("cache_key")  # 이 대화의 첫 답이 캐시에서 나왔으면 그 항목의 키가 있다
        try:
            if req.helpful and turn and not key:  # 에이전트가 새로 쓴 답을 맞다고 했다
                await cache.astore(prompt=turn[0], response=turn[1], metadata={"source": "thumbs_up"})
                result = "stored"
            elif not req.helpful and key:  # 캐시에서 나온 답을 틀렸다고 했다. 지우면 다음 사람은 에이전트의 답을 받는다
                await cache.adrop(keys=[key])
                result = "removed"
        except CACHE_ERRORS as exc:  # 캐시가 고장 나도 평가 요청은 실패하지 않는다
            logger.warning("cache unavailable", extra={"error": type(exc).__name__})
    logger.info("feedback", extra={"helpful": req.helpful, "cache": result})
    return FeedbackResponse(cache=result)
