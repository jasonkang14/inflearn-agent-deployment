"""시맨틱 캐시 (redis-cache).

누가 맞다고 확인한 답이 있는 질문이면 에이전트를 돌리지 않고 그 답을 돌려준다. 글자가 같을 필요는 없다 —
질문의 임베딩끼리 거리가 `cache_distance` 이하면 같은 질문으로 본다.

- 요청은 캐시에 아무것도 넣지 않는다. 에이전트의 답은 틀릴 수 있는데, 넣는 순간 그 답이 모두의 답이 된다.
- 답이 들어가는 길은 둘뿐이다. 사용자가 👍를 눌렀거나(`routers/feedback.py`), 골든 정답을 스크립트로 넣었거나(`scripts/seed_cache.py`).
- 캐시는 Redis에 산다. 앱 워커가 몇 개든, 앱을 재시작해도 같은 캐시를 본다. 저장과 검색은 redisvl의 `SemanticCache`가 한다.
- 대화의 첫 질문만 캐시에서 찾는다. 두 번째 질문부터는 앞의 대화에 따라 답이 달라진다("그럼 반차는요?").
- 캐시가 고장 나도 서비스는 답한다. Redis에 못 닿으면 로그 한 줄을 남기고 캐시가 없는 것처럼 에이전트를 돌린다.
- 에이전트의 미들웨어로 넣는다. 캐시에서 답해도 에이전트 실행 한 번이라서 대화 기록에 남고 트레이스(`chat`)도 생긴다.
"""

import logging
from typing import NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import before_agent
from langchain_core.messages import AIMessage
from redis.exceptions import RedisError
from redisvl.exceptions import RedisVLError
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import OpenAITextVectorizer

from app.cache_judge import build_judge
from app.config import Settings

logger = logging.getLogger("app.cache")

CACHE_ERRORS = (RedisError, RedisVLError)  # Redis가 내려갔거나 색인이 지워졌을 때 나는 예외


class CachedState(AgentState):
    cached: NotRequired[bool]  # 이번 턴의 답이 캐시에서 나왔나 — lookup이 적고 라우터가 읽는다
    cache_key: NotRequired[str]  # 첫 질문에 답한 캐시 항목의 Redis 키 — 👎가 오면 이 항목을 지운다


def build_cache(settings: Settings) -> SemanticCache:
    """캐시를 연다. 앱과 시드 스크립트가 같은 설정으로 열어야 같은 색인을 본다."""
    return SemanticCache(
        name="answers",
        redis_url=settings.redis_url,
        vectorizer=OpenAITextVectorizer(model=settings.embedding_model),  # 문서를 색인한 것과 같은 임베딩 모델
        distance_threshold=settings.cache_distance,
        ttl=settings.cache_ttl,
    )


def cache_lookup(cache: SemanticCache, judge_model: str | None):
    """에이전트가 시작할 때 캐시를 찾는 미들웨어. 끝날 때 넣는 미들웨어는 없다."""
    judge = build_judge(judge_model) if judge_model else None  # redis-cache: 모델을 넘기면(CACHE_JUDGE=true) 찾은 답을 내주기 전에 그 모델이 한 번 더 본다

    # LangChain 문서(Middleware → Agent jumps): 돌려준 값에 jump_to="end"가 있으면 모델을 부르지 않고 끝으로 간다
    @before_agent(state_schema=CachedState, can_jump_to=["end"])
    async def lookup(state: CachedState, runtime) -> dict:
        if len(state["messages"]) > 1:  # 첫 질문이 아니다
            return {"cached": False}
        try:
            hits = await cache.acheck(prompt=state["messages"][-1].text)
        except CACHE_ERRORS as exc:  # 캐시 없이 답한다
            logger.warning("cache unavailable", extra={"error": type(exc).__name__})
            return {"cached": False}
        distance = round(hits[0]["vector_distance"], 4) if hits else None
        agreed = None  # 판정을 안 썼으면 None이다
        if hits and judge is not None:  # redis-cache: 거리가 가까워도 답이 다른 질문이 있어서, 이 답을 내줘도 되는지 작은 모델이 한 번 더 본다 (cache_judge.py)
            agreed = await judge(state["messages"][-1].text, hits[0])
            if not agreed:
                hits = []
        logger.info("cache", extra={"hit": bool(hits), "distance": distance, "judge": agreed})
        if not hits:
            return {"cached": False}
        return {"messages": [AIMessage(hits[0]["response"])], "cached": True, "cache_key": hits[0]["key"], "jump_to": "end"}

    return lookup
