"""7.2 — 난이도 라우팅/캐스케이드: 쉬운 질문은 mini, 어려운 질문만 gpt-4.1.

이전 강의(최적화) 노트북의 구조를 서비스로 이식했다. 차이 두 가지:
- 분류기가 비동기다 — 요청 경로에서 이벤트 루프를 막지 않는다 (2.3의 교훈)
- mini 에이전트는 **도구 내부 LLM까지** mini다 — 노트북에서는 도구가 모듈 전역 gpt-4.1을 물고 있어서
  라우팅해도 도구 비용은 그대로였다. 팩토리(2.1)가 있어서 가능해진 개선.
"""

import logging
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger("app.routing")


class Difficulty(BaseModel):
    level: Literal["simple", "complex"] = Field(
        description="simple = 단일 문서에서 사실 하나(금액·시각·기한·규칙)를 찾으면 되는 질문, "
        "complex = 여러 문서를 대조하거나 조건 분기·종합이 필요한 질문"
    )


def build_classifier(settings: Settings):
    """mini 모델 기반 난이도 분류기. 분류 자체도 비용(+호출 1회)이므로 가장 싼 모델을 쓴다."""
    mini = ChatOpenAI(model=settings.small_llm_model, max_tokens=16)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Classify the difficulty of a company-policy QnA question as 'simple' or 'complex'. "
                "simple: one fact from one document. complex: needs several documents, comparison, or conditional reasoning.",
            ),
            ("user", "{q}"),
        ]
    )
    chain = prompt | mini.with_structured_output(Difficulty)

    async def classify(question: str, callbacks=None) -> str:
        """callbacks: 분류기 호출의 토큰도 그 요청의 usage·비용에 넣으려고 받는다 (분류도 공짜가 아니다)."""
        try:
            result = await chain.ainvoke({"q": question}, {"callbacks": callbacks or []})
            return result.level
        except Exception as exc:
            # 분류 실패는 비싼 모델로 — 정확도 우선. 다만 조용히 넘기지 않는다: 실패가 잦으면 비용이 몰래 오른다
            logger.warning("classifier failed → complex", extra={"extra_fields": {"error": f"{type(exc).__name__}: {exc}"[:200]}})
            return "complex"

    return classify
