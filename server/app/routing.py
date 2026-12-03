"""질문 난이도로 모델을 고른다 (model-routing — 다 고친 서비스 위에서).

쉬운 질문은 작은 모델(`small_llm_model`)로 내려 보내고, 어려운 질문은 기본 모델(`llm_model`)이 그대로 답한다.
LangChain 문서(Models → Dynamic model selection)의 방식 그대로다: 미들웨어가 모델을 부르기 직전에 요청의 모델을 바꾼다.
분류는 요청마다 한 번, 에이전트가 시작하기 전에 한다. 분류기도 에이전트 안에서 도니까 그 비용과 시간이 같은 트레이스(`chat`)에 들어간다.
"""

import logging
from typing import Literal, NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    before_agent,
    wrap_model_call,
)
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger("app.routing")

CLASSIFIER_PROMPT = """You classify questions sent to a company-policy Q&A assistant.
simple: the answer is one fact or one rule found in a single policy document.
complex: the answer needs two or more documents, a comparison, or reasoning over conditions (amounts, roles, exceptions)."""


class Difficulty(BaseModel):
    level: Literal["simple", "complex"] = Field(description="simple or complex")


class RoutedState(AgentState):
    difficulty: NotRequired[str]  # 이번 턴의 난이도 — classify가 적고 pick_model이 읽는다


def route_by_difficulty(small_llm_model: str) -> list:
    """미들웨어 둘을 돌려준다: 난이도를 적는 것, 그 난이도로 모델을 바꾸는 것. 분류도 작은 모델이 한다."""
    small_llm = ChatOpenAI(model=small_llm_model, use_responses_api=True, temperature=1)
    classifier = small_llm.with_structured_output(Difficulty)

    @before_agent(state_schema=RoutedState)  # 요청마다 한 번. 돌려준 값이 대화 상태에 더해진다
    async def classify(state: RoutedState, runtime) -> dict:
        question = state["messages"][-1].text  # 방금 들어온 사람 메시지
        level = (await classifier.ainvoke([("system", CLASSIFIER_PROMPT), ("user", question)])).level
        logger.info("routed", extra={"difficulty": level})  # tracing-baseline의 JSON 로그 한 줄 — 몇 개가 어디로 갔는지 센다
        return {"difficulty": level}

    @wrap_model_call
    async def pick_model(request: ModelRequest, handler) -> ModelResponse:
        if request.state.get("difficulty") == "simple":
            request = request.override(model=small_llm)
        return await handler(request)

    return [classify, pick_model]
