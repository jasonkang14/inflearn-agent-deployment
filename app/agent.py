"""사내 문서 Q&A 에이전트 — 서비스 버전 (2.1).

원본 `agents/inhouse_agent.py`(노트북 셀 스타일)와 로직은 동일하다. 차이는 구조:

- **import 부작용 없음** — 이 모듈을 import해도 LLM 클라이언트나 벡터DB 연결이
  생기지 않는다. 원본은 import하는 순간 모듈 스코프에서 Chroma가 열렸다(키가 없으면 import 자체가 실패).
- **설정 분리** — 모델명·경로가 코드 상수가 아니라 `Settings`에서 온다.
- **팩토리** — `create_inhouse_agent()`가 필요한 시점(서버 기동)에 조립한다.
  도구는 전역이 아니라 클로저로 `llm`/`search`를 받는다 → 테스트·재구성이 쉬워지고,
  3장에서 checkpointer를, 7.2에서 다른 모델을 끼워 넣을 자리가 생긴다.
"""

from typing import List

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import ROOT, Settings
from app.retrieval import build_search, build_vector_store

SYSTEM_PROMPT = """You are an AI assistant that helps employees answer questions about company policies and procedures.
First use the `check_faq` tool to see if the question is in the FAQ. If it is, use the provided context to answer the question.
If the question is not in the FAQ, use the `get_document_name` tool to determine which document is most relevant to the question,
and then use the `retriever_tool` to retrieve
Use the tools provided to you to answer the user's question
Please provide a final answer to the user's question based on the information you have retrieved from your tool without adding any extra information.
Make sure not to mention anything that is not in the retrieved documents or the FAQ context in your final answer."""

FAQ_SOURCE = "employee_benefits_and_welfare_faq"

PRIMER_PATH = ROOT / "prompts" / "primer.txt"


def build_system_prompt(settings: Settings, base: str = SYSTEM_PROMPT) -> str:
    """7.1: 캐시가 걸리는 구조 — 요청마다 **바이트 단위로 동일한** 프리픽스를 앞에 둔다.

    OpenAI 자동 프롬프트 캐싱은 "1,024 토큰 이상의 동일 프리픽스"에만 적중한다. 이 에이전트의 시스템
    프롬프트+도구 정의는 그에 못 미쳐 매 요청이 정가다(6.2에서 cache_read_tokens=0). 프라이머(문서 카탈로그·
    답변 규칙·용어·예시 — 패딩이 아니라 실제로 쓸모 있는 고정 텍스트)를 붙여 임계값을 넘기면 두 번째 요청부터
    이 구간이 75% 할인된다. 반드시 "안정적인 내용"이어야 한다 — 타임스탬프·세션ID 하나만 섞여도 프리픽스가
    매번 달라져 캐시가 깨진다.
    """
    if not settings.cache_primer:
        return base
    return base + "\n\n" + PRIMER_PATH.read_text(encoding="utf-8")


def make_llm(settings: Settings, model: str | None = None, *, faulty: bool = True) -> ChatOpenAI:
    """LLM 한 개. stream_usage=True(4.1). faulty=True면 10.1의 장애 주입(FAULT_INJECT)이 걸린다 — 폴백 모델은 faulty=False."""
    llm = ChatOpenAI(model=model or settings.llm_model, max_tokens=settings.max_tokens, stream_usage=True)
    if faulty and settings.fault_inject:
        from app.reliability import FaultInjector

        llm = FaultInjector(settings.fault_inject).wrap(llm)
    return llm


class TrimHistoryMiddleware(AgentMiddleware):
    """7.1: 모델 호출 직전에 메시지 창을 자른다 — 저장(checkpointer)은 그대로, **모델에 보내는 것**만.

    - keep_prefix(naive=False): 시스템 프리픽스는 유지하고 최근 N개 **턴**만 (캐시 유지, 도구 호출 짝 보존)
    - naive(naive=True)       : 앞쪽(시스템 포함)을 잘라 최근 N개 **메시지**만 (캐시가 죽고, 짝이 갈려 400 — 수업 시연용)

    ⚠️ 서비스는 ainvoke/astream(비동기)으로, 노트북·스크립트는 invoke(동기)로 에이전트를 부른다.
       @wrap_model_call 데코레이터로 한쪽만 만들면 반대쪽에서 NotImplementedError로 **전 요청이 죽는다**
       (async만 구현 → 스크립트가 죽고, sync만 구현 → 서비스가 500). 그래서 AgentMiddleware를 상속해 둘 다 구현한다.
    """

    def __init__(self, turns: int, naive: bool = False):
        super().__init__()
        self.turns, self.naive = turns, naive

    @staticmethod
    def trim_to_last_turns(msgs: list, turns: int) -> list:
        """최근 `turns`개의 **대화 턴**만 남긴다 (턴 = 사람 메시지 ~ 다음 사람 메시지 직전).

        메시지 개수로 자르면 안 되는 이유(실제로 밟은 함정 2종):
          ① `msgs[-n:]` → tool_calls / ToolMessage 짝이 갈려 OpenAI 400
             ("messages with role 'tool' must be a response to a preceeding message with 'tool_calls'")
          ② `trim_messages(start_on="human")` → 도구 호출이 많은 요청에서 **빈 목록**이 되어
             모델이 입력 없이 또 도구를 부르는 **무한 루프**
        턴 경계로 자르면 각 턴이 self-contained라 짝이 절대 갈리지 않고, 진행 중인 턴은 통째로 보존된다.
        """
        starts = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]
        if len(starts) <= turns:
            return msgs
        return msgs[starts[-turns] :]

    def _trim(self, request):
        msgs = list(request.messages)
        if len(msgs) <= self.turns:  # 메시지 수 ≤ 턴 수면 사람 메시지도 ≤ 턴 수 → 자를 게 없다(naive도 시스템 프롬프트를 지우지 않게)
            return request
        if self.naive:
            # 순진한 방식: 뒤에서 n개만 남기고 시스템 프롬프트도 버린다 → ① 프리픽스가 사라져 캐시가 죽고 ② 짝이 갈리면 400
            return request.override(messages=msgs[-self.turns :], system_message=None)
        return request.override(messages=self.trim_to_last_turns(msgs, self.turns))

    def wrap_model_call(self, request, handler):
        return handler(self._trim(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._trim(request))


def build_middleware(settings: Settings) -> list:
    """7.1: 히스토리 트리밍 (TRIM_MODE) + 10.1: 재시도·폴백.

    목록의 첫 항목이 가장 바깥이다 → [Fallback, Retry, Trim]: 모델 호출이 실패하면 재시도 후 백업 모델로,
    트리밍은 매 (재)시도 직전에 적용된다.
    """
    middleware: list = []
    if settings.fallbacks:
        from app.reliability import reliability_middleware

        middleware += reliability_middleware(settings, make_llm(settings, settings.small_llm_model, faulty=False))
    if settings.trim_mode != "off":
        middleware.append(TrimHistoryMiddleware(turns=settings.history_turns, naive=settings.trim_mode == "naive"))
    return middleware


class CheckFaqResponse(BaseModel):
    is_in_faq: bool
    context: list[Document]


def create_inhouse_agent(
    settings: Settings,
    checkpointer=None,
    search=None,
    model: str | None = None,
    system_prompt: str | None = None,
    llm=None,
):
    """에이전트를 조립해 반환한다. 도구·프롬프트는 원본과 동일.

    - checkpointer: 3장에서 세션(대화 기록) 저장소를 끼워 넣는 자리.
    - search: 검색 함수를 밖에서 만들어 공유할 때 (라우팅으로 에이전트가 2개여도 검색 스택은 하나).
    - model: 다른 모델의 에이전트를 만들 때 (7.2 라우팅). 도구 내부의 LLM 호출도 같은 모델을 쓴다 —
      라우팅이 진짜 비용을 줄이려면 도구 안까지 싼 모델이어야 한다.
    - system_prompt: 9.4 자동 개선 루프가 후보 프롬프트를 같은 에이전트 구조로 평가할 때.
    - llm: 모델 객체를 직접 넘길 때 (10.1의 with_fallbacks 함정 재현용 — 평소에는 make_llm이 만든다).
    """
    llm = llm or make_llm(settings, model)
    if search is None:
        search = build_search(settings, build_vector_store(settings))

    @tool
    def check_faq(question: str) -> CheckFaqResponse:
        """Check if the question is in the FAQ.
        If the question is in the FAQ, return the context of the question.
        Otherwise, return an empty list.
        """
        context = search(question, FAQ_SOURCE)
        check_faq_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a helpful assistant that checks if the question is in the FAQ.
If the question is in the FAQ, return 'Yes'. Otherwise, return 'No'.""",
                ),
                ("user", "Question: {question}\nContext: {context}"),
            ]
        )
        check_faq_chain = check_faq_prompt | llm | StrOutputParser()
        is_in_faq = check_faq_chain.invoke({"question": question, "context": context})
        return {
            "is_in_faq": is_in_faq == "Yes",
            "context": context if is_in_faq == "Yes" else [],
        }

    @tool
    def get_document_name(question: str) -> str:
        """Get the document name based on the question."""
        determine_document_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a helpful assistant that determines the most relevant document name based on the user's question.
Choose from the following document names:
- delegation_of_authority
- employee_benefits_and_welfare_guide
- employee_handbook_and_hr_policy
- expense_management_guide
- it_support_guide
- legal_and_compliance_policy

Return ONLY the document name (e.g., 'it_support_guide').

Examples:
- If the question is about who can approve expenses, return 'delegation_of_authority' or 'expense_management_guide' as appropriate.
- If the question is about employee benefits, return 'employee_benefits_and_welfare_guide'.
- If the question is about HR policies or the employee handbook, return 'employee_handbook_and_hr_policy'.
- If the question is about IT support or technical issues, return 'it_support_guide'.
- If the question is about legal or compliance matters, return 'legal_and_compliance_policy'.
""",
                ),
                ("user", "Question: {question}"),
            ]
        )
        determine_document_chain = determine_document_prompt | llm | StrOutputParser()
        document_name = determine_document_chain.invoke({"question": question})
        return document_name

    @tool
    def retriever_tool(question: str, document_name: str) -> List[Document]:
        """Retrieve the document based on the question and document name."""
        context = search(question, document_name)
        return context

    return create_agent(
        model=llm,
        tools=[retriever_tool, check_faq, get_document_name],
        system_prompt=build_system_prompt(settings, system_prompt or SYSTEM_PROMPT),  # 7.1: 프라이머 · 9.4: 후보도 같은 프라이머를 붙여 평가
        checkpointer=checkpointer,
        middleware=build_middleware(settings),  # 7.1: 히스토리 트리밍
    )
