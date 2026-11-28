"""시맨틱 캐시의 판정 (redis-cache) — 캐시에서 찾은 답을 내주기 전에 작은 모델이 한 번 더 본다. CACHE_JUDGE=true일 때만 쓴다.

임베딩 거리는 글이 얼마나 비슷한지를 본다. '국내 출장 식비'와 '해외 출장 식비'는 거리 0.113으로 가깝지만 답이 다르다.
문턱을 조이면 그런 질문은 걸러지는데, 같은 뜻을 다르게 쓴 질문도 같이 걸러진다(0.10에서 14쌍 중 0쌍).
그래서 임베딩은 문턱을 넓혀서 후보만 찾고, 그 답을 내줘도 되는지는 모델이 읽고 정하게 한다.

- 판정은 후보가 있을 때만 돈다. 후보가 없으면 지금까지와 같다.
- 대가는 시간이다. 캐시에 맞은 요청도 모델을 한 번 부르고, 판정이 아니라고 한 요청은 그만큼 더 기다린 뒤 에이전트로 간다.
- 모델은 재서 고른다(`scripts/cache_sweep.py --judge`). 너무 작은 모델은 같은 뜻의 질문도 다르다고 한다.
"""

import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger("app.cache")


class Verdict(BaseModel):
    same: bool = Field(description="true only if the cached answer fully and correctly answers the NEW question")


# 질문끼리 같은지를 묻지 않고, 저장된 답이 새 질문의 답이 되는지를 묻는다. 표현만 다른 질문을 놓치지 않으려는 것이다
JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You guard an answer cache for a company-policy Q&A service.
Read the NEW question and the CACHED answer. Wording, word order, politeness and synonyms do not matter.
Say true if a person who asked the NEW question would be correctly and fully answered by the CACHED answer.
Say false if the CACHED answer is about a different subject, place, person, condition or time than the NEW question asks about, or leaves part of it unanswered.""",
        ),
        ("user", "NEW question: {new}\nCACHED question: {cached}\nCACHED answer: {answer}"),
    ]
)


def build_judge(settings: Settings):
    """판정 함수를 돌려준다. 캐시의 lookup이 답을 내주기 직전에 부른다."""
    chain = JUDGE_PROMPT | ChatOpenAI(model=settings.cache_judge_model, use_responses_api=True, temperature=1).with_structured_output(Verdict)

    async def judge(question: str, hit: dict) -> bool:
        """hit은 캐시에서 찾은 항목이다. prompt가 그때의 질문, response가 그때의 답이다."""
        try:
            verdict = await chain.ainvoke({"new": question, "cached": hit["prompt"], "answer": hit["response"]})
        except OpenAIError as exc:  # 판정을 못 받았으면 내주지 않는다. 에이전트가 새로 답한다
            logger.warning("cache judge failed", extra={"error": type(exc).__name__})
            return False
        # 어떤 두 질문을 비교했는지 남긴다. 틀린 판정을 로그에서 찾으려는 것이다
        logger.info("cache judge", extra={"same": verdict.same, "question": question, "cached_question": hit["prompt"]})
        return verdict.same

    return judge
