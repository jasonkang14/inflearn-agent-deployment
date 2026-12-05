"""질문 종류(task_type)로 모델을 고른다 (model-routing — 다 고친 서비스 위에서).

지금은 종류가 둘이다: 쉬운 질문(simple)은 작은 모델(`small_llm_model`)로 내려 보내고, 어려운 질문(complex)은 기본 모델(`llm_model`)이 그대로 답한다.
LangChain 문서(Models → Dynamic model selection)의 방식 그대로다: 미들웨어가 모델을 부르기 직전에 요청의 모델을 바꾼다.
분류는 요청마다 한 번, 에이전트가 시작하기 전에 한다. 분류기도 에이전트 안에서 도니까 그 비용과 시간이 같은 트레이스(`chat`)에 들어간다.
"""

import logging
from typing import Literal

from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    before_agent,
    wrap_model_call,
)
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict  # typing.TypedDict는 AgentState와 섞으면 metaclass 오류가 난다

logger = logging.getLogger("app.routing")

CLASSIFIER_PROMPT = """You classify questions sent to a company-policy Q&A assistant.
simple: the answer is one fact or one rule found in a single policy document.
complex: the answer needs two or more documents, a comparison, or reasoning over conditions (amounts, roles, exceptions)."""


class TaskType(TypedDict):  # docstring이 스키마 설명으로 모델에 간다 — 없으면 dict의 docstring이 간다
    """Which kind of question this is."""

    task_type: Literal["simple", "complex"]  # bool 대신 이름 — 코딩·데이터 분석·리서치 같은 종류를 더하고 종류마다 모델·프롬프트를 고르려고


class RoutedState(AgentState, TaskType):
    """분류기가 내는 모양 그대로 대화 상태에 칸을 더한다 — classify가 적고 pick_model이 읽는다."""


def route_by_task_type(small_llm_model: str) -> list:
    """미들웨어 둘을 돌려준다: task_type을 적는 것, 그 task_type으로 모델을 바꾸는 것. 분류도 작은 모델이 한다."""
    small_llm = ChatOpenAI(model=small_llm_model, use_responses_api=True, temperature=1)
    classifier = small_llm.with_structured_output(TaskType, strict=True)  # TypedDict는 strict를 켜야 OpenAI가 정한 값만 낸다

    @before_agent(state_schema=RoutedState)  # 요청마다 한 번. 돌려준 값이 대화 상태에 더해진다
    async def classify(state: RoutedState, runtime) -> TaskType:
        question = state["messages"][-1].text  # 방금 들어온 사람 메시지
        result = await classifier.ainvoke([("system", CLASSIFIER_PROMPT), ("user", question)])  # {"task_type": ...}
        logger.info("routed", extra=result)  # tracing-baseline의 JSON 로그 한 줄 — 몇 개가 어디로 갔는지 센다
        return result

    @wrap_model_call
    async def pick_model(request: ModelRequest, handler) -> ModelResponse:
        if request.state.get("task_type") == "simple":
            request = request.override(model=small_llm)
        return await handler(request)

    return [classify, pick_model]
