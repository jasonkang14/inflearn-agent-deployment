"""사내 문서 Q&A 에이전트 — 서비스 버전 (fastapi-server ~ conversation-memory).

원본 `agents/inhouse_agent.py`(노트북 셀 스타일)와 로직은 동일하다. 차이는 구조:

- **import 부작용 없음** — 이 모듈을 import해도 LLM 클라이언트나 벡터DB 연결이
  생기지 않는다. 원본은 import하는 순간 모듈 스코프에서 Chroma가 열렸다(키가 없으면 import 자체가 실패).
- **설정 분리** — 모델명·경로가 코드 상수가 아니라 `Settings`에서 온다.
- **팩토리** — `create_inhouse_agent()`가 필요한 시점(서버 기동)에 조립한다.
  도구는 전역이 아니라 클로저로 `llm`/`retriever`를 받는다 — 검색 호출(`filter={"source": ...}`)은 원본과 같다.
- **끝까지 await (react-client)** — 엔드포인트가 `await agent.ainvoke`로 부르므로 도구도 `async def` + `await ...ainvoke`.
  도구가 동기(`def`)면 LangChain이 기본 스레드풀(이 맥에선 14개)에서 돌려서, 안의 LLM 호출이 스레드를 몇 초씩 붙잡는다.
  (Chroma는 비동기 검색이 없어 `retriever.ainvoke`도 검색 자체는 잠깐 스레드에서 돈다)
- **대화 기억 (conversation-memory)** — `checkpointer`를 받아 `create_agent`에 넘긴다(LangChain 문서의 short-term memory).
  같은 `thread_id`로 부르면 지난 메시지를 이어 붙여 다시 읽는다. 어디에 저장할지는 부르는 쪽(lifespan)이 정한다.
- **프롬프트 캐싱 (prompt-caching)** — 긴 대화는 최근 몇 턴만 보낸다(`keep_recent_turns`). 저장된 대화는 건드리지 않는다.
  캐시 문턱을 넘기려고 붙이는 고정 내용(`REFERENCE`)은 재 보고 기본은 껐다 — gpt-5.4에서는 읽혀도 붙인 만큼 겨우 돌려받는다.
- **모델 라우팅 (model-routing)** — `ROUTING=true`면 요청마다 난이도를 분류해서 쉬운 질문은 작은 모델(`small_llm_model`)이 답한다
  (`app/routing.py`). 비용은 줄지만 어려운 문항 정확도도 내려가서 기본은 꺼져 있다.
"""

import logging
from pathlib import Path
from typing import List

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.cache import SemanticCache, cache_lookup
from app.config import Settings
from app.rerank import build_scorer, reorder, rerank_scores
from app.retrieval import TOP_K, build_hybrid_retriever, build_vector_store, explain_hybrid, scored
from app.routing import route_by_task_type

logger = logging.getLogger("app.retrieval")  # RETRIEVAL_LOG=true일 때만 쓴다 (hybrid-search)

SYSTEM_PROMPT = """You are an AI assistant that helps employees answer questions about company policies and procedures.
First use the `check_faq` tool to see if the question is in the FAQ. If it is, use the provided context to answer the question.
If the question is not in the FAQ, use the `get_document_name` tool to determine which document is most relevant to the question,
and then use the `retriever_tool` to retrieve
Use the tools provided to you to answer the user's question
Please provide a final answer to the user's question based on the information you have retrieved from your tool without adding any extra information.
Make sure not to mention anything that is not in the retrieved documents or the FAQ context in your final answer."""

# hybrid-search: 하이브리드 검색을 켰을 때의 지시문. 문서를 고르는 단계도, FAQ를 먼저 보는 단계도 없다 — 검색기가 FAQ까지 문서 전체에서 찾는다.
# FAQ를 먼저 보면 FAQ에 있는 질문은 FAQ만 읽고 답한다. FAQ는 요약이라 비율·구간이 빠진 곳이 있다(동호회 50%, 근속 4~6년 연차).
# 검색 결과에는 여러 문서의 청크가 섞여 온다 → 질문과 상관없는 청크는 버리고, 문서끼리 규칙이 다르면 어느 문서의 규칙인지 밝히게 한다.
HYBRID_SYSTEM_PROMPT = """You are an AI assistant that helps employees answer questions about company policies and procedures.
Use the `search_documents` tool to search all company documents, the FAQ included.
The search returns passages from several documents, and each passage carries the name of its document in `source`.
Answer only from the passages that are about the question. Ignore the other passages, even though they were returned.
If passages from two documents give different rules for the same thing, say which document each rule comes from.
Please provide a final answer to the user's question based on the information you have retrieved from your tool without adding any extra information.
Make sure not to mention anything that is not in the retrieved documents in your final answer."""

# online-eval: 바꿔 볼 지시문은 여기에 파일로 둔다. server/app 안이라 이미지에 같이 들어간다
PROMPTS = Path(__file__).resolve().parent / "prompts"


def system_instructions(settings: Settings) -> str:
    """서비스가 쓰는 지시문 (online-eval). SYSTEM_PROMPT_FILE이 있으면 그 파일이고, 없으면 위에 적힌 것이다.

    지시문을 바꿔 볼 때 코드를 고치지 않는다. 후보를 파일로 두고 설정으로 골라서 띄운 다음, 같은 질문으로 재서 정한다.
    파일이 없으면 여기서 예외가 나고 서버가 뜨지 않는다 — 엉뚱한 지시문으로 조용히 뜨는 것보다 낫다.
    """
    if settings.system_prompt_file:
        return (PROMPTS / settings.system_prompt_file).read_text(encoding="utf-8").strip()
    return HYBRID_SYSTEM_PROMPT if settings.hybrid_search else SYSTEM_PROMPT


# prompt-caching: OpenAI는 요청의 앞부분(프리픽스)이 이전 요청과 글자 하나까지 같을 때만 그 부분을 캐시에서 읽는다(입력 단가의 10%).
# 위 프롬프트와 도구 정의는 질문까지 합쳐도 289토큰이라 한 번도 걸리지 않았다 → 모든 질문에 똑같이 쓰는 문서 목차·사내 용어를 뒤에 붙여 문턱을 넘긴다.
# 여기에는 바뀌지 않는 것만 둔다. 날짜·사용자 이름·세션 id가 한 글자라도 섞이면 요청마다 앞부분이 달라져 캐시가 깨진다.
REFERENCE = """## 사내 문서 목차 (문서 이름: 다루는 내용) — 질문에 맞는 문서를 고를 때 본다
- delegation_of_authority (전결 규정): 목적, 적용 범위, 전결 권한 표(인사, 연봉 조정, 연차·휴가, 예산, 출장비, 법인카드, 소모품·도서 구입비, 계약 체결, 사내 규정 제정·개정, 정보 보안 정책 변경, 법적 분쟁 대응을 팀장·부서장·본부장·대표이사 중 누가 승인하는지), 책임과 의무, 권한 위임(부재 시), 전결 요청 절차, 전결 기록 관리, 규정 변경, 문의
- employee_benefits_and_welfare_faq (복리후생 FAQ): 연차 휴가 사용, 연차 계산, 미사용 연차, 출산 휴가 시작, 육아 휴가 대상, 경조 휴가 사유, 경조사 지원금 신청, 외부 교육비 신청, 온라인 교육 플랫폼, 문화의 날 지원금, 동호회 지원금 신청, 통신비 지원, 기념일 선물, 복리후생 문의처
- employee_benefits_and_welfare_guide (복리후생 가이드): 목적, 적용 대상, 건강 보험(단체 실손 보험), 정기 건강 검진, 연차 유급 휴가(근속 연수별 일수), 출산 및 육아 휴가, 경조 휴가(사유별 일수), 유연 근무제(재택 근무, 시차 출근), 교육비 지원(외부 교육, 자격증 응시료), 온라인 교육 플랫폼 지원, 사내 동호회 지원, 문화의 날, 경조사 지원금(사유별 금액), 경조사 화환 지원, 통신비 지원, 기념일 선물, 직원 식사 지원, 신청 절차, 인사팀 연락처
- employee_handbook_and_hr_policy (직원 핸드북과 인사 정책): 목적, 적용 범위, 채용 절차, 근로 계약, 수습 기간, 근로 시간(점심 시간, 유연 근무), 지각·결근, 연차 유급 휴가, 출산 및 육아 휴가, 경조 휴가, 급여 지급(지급일, 초과 근무 수당), 성과 평가, 복리 후생, 기밀 유지, 업무 기기 사용(분실 신고), 직장 내 성희롱 및 괴롭힘 예방, 퇴사 신청(사직서, 인수인계), 퇴직금(회사 자산 반납), 징계 사유, 징계 절차
- expense_management_guide (경비 관리 가이드): 경비 신청 절차(신청서 항목, 증빙), 경비 승인 권한(금액별), 출장비 지급 기준(국내, 해외), 교통비(항공, 자가용, 택시), 숙박비(국내, 해외 지역별), 식비(국내 끼니별, 해외 지역별), 소모품비 신청, 도서 구입비, 법인카드 신청, 법인카드 사용 제한(주류), 법인카드 정산, 경조사 지원 기준, 예산 수립, 예산 초과 지출, 정산 기한, 정산 검토, 오류 처리
- it_support_guide (IT 지원 가이드): 지원 대상, IT 지원 시간(응급 전화), IT 지원 담당자(네트워크, 계정·보안, 소프트웨어·시스템), 비밀번호 관리, 계정 잠금 및 해제, 사내 네트워크 접속, VPN 접속 오류 해결, 소프트웨어 설치, 업데이트 및 유지보수, 사내 장비 사용(분실·파손 보고), 장비 반납, 데이터 보호, 파일 공유(외부 공유), 지원 요청 방법, 지원 요청 내용, 응급 지원
- legal_and_compliance_policy (법무 및 컴플라이언스 정책): 개인정보 수집, 개인정보 사용, 개인정보 보관 및 파기, 기밀 정보 정의, 기밀 유지 의무, 기밀 정보 보호, 근로 기준법 준수(시간 외·휴일 수당), 직장 내 성희롱 예방, 직장 내 괴롭힘 금지, 위반 행위 제재(징계 종류), 징계 절차, 법률 상담, 외부 법률 자문, 규정 변경

## 여러 문서에 나오는 주제 (문서마다 내용이 다를 수 있다)
- 연차, 출산·육아 휴가, 경조 휴가: 복리후생 가이드, 직원 핸드북, 복리후생 FAQ
- 경조사 지원금: 복리후생 가이드, 경비 관리 가이드, 복리후생 FAQ
- 예산·출장비·법인카드·소모품 승인: 전결 규정(직책별), 경비 관리 가이드(금액별)
- 교육비, 동호회, 통신비 지원: 복리후생 가이드, 직원 핸드북, 복리후생 FAQ
- 건강 보험, 유연 근무제: 복리후생 가이드, 직원 핸드북
- 초과 근무 수당, 기밀 유지, 성희롱·괴롭힘, 징계: 직원 핸드북, 법무 및 컴플라이언스 정책
- 회사 장비 사용·분실·반납: 직원 핸드북, IT 지원 가이드

## 사내 용어
- 전결: 위임받은 범위 안에서 결재권자를 대신해 최종 승인하는 것. 전결권자는 그 권한을 가진 직책자다.
- 품의·상신: 결재를 올리는 것. 반려: 결재를 거부하는 것.
- 정산: 쓴 경비를 증빙과 함께 회사에 청구하고 마감하는 절차.
- 경조사: 결혼·출산·사망 같은 일. 경조 휴가와 경조사 지원금이 따로 있다.
- 복리후생: 급여 외에 회사가 주는 혜택 전체(휴가, 지원금, 보험, 검진 등)."""


def keep_recent_turns(turns: int):
    """prompt-caching: 모델에 보내는 대화를 최근 N턴으로 줄인다 — 저장된 대화(checkpointer)는 그대로다.

    대화가 길어지면 턴마다 지난 메시지를 전부 다시 보낸다. 줄이려고 메시지 개수로 자르면(`messages[-3:]`)
    도구 호출과 그 결과가 갈라져 OpenAI가 400을 낸다. 그래서 턴 단위로 자른다 — 턴 = 사람 메시지부터 다음 사람 메시지 직전까지.

    LangChain 문서(short-term memory)의 예제는 `@before_model`에서 `RemoveMessage`로 저장된 대화까지 지운다.
    이 서비스는 화면이 저장된 대화로 말풍선을 다시 그리므로(conversation-memory), 저장은 두고 보내는 것만 줄이는 `@wrap_model_call`을 쓴다.
    """

    @wrap_model_call  # 모델을 부르기 직전의 요청을 바꿀 수 있는 훅. 서비스는 ainvoke/astream만 쓰므로 async 하나면 된다
    async def trim_history(request: ModelRequest, handler) -> ModelResponse:
        starts = [i for i, message in enumerate(request.messages) if message.type == "human"]  # 각 턴이 시작하는 자리
        if len(starts) > turns:
            # 시스템 프롬프트는 messages에 없다(request.system_message) → 자른 뒤에도 요청의 맨 앞은 그대로다
            request = request.override(messages=request.messages[starts[-turns] :])
        return await handler(request)

    return trim_history


def create_inhouse_agent(settings: Settings, checkpointer: BaseCheckpointSaver, cache: SemanticCache | None = None):
    """에이전트를 조립해 반환한다. 도구·프롬프트는 원본과 같다. checkpointer = 대화 기록 저장소 (conversation-memory) · cache = 시맨틱 캐시 (redis-cache)."""
    llm = ChatOpenAI(model=settings.llm_model, use_responses_api=True, temperature=1)
    store = build_vector_store(settings)
    retriever = store.as_retriever()

    @tool
    async def check_faq(question: str) -> dict:
        """Check if the question is in the FAQ.
        If the question is in the FAQ, return the context of the question.
        Otherwise, return an empty list.
        """
        context = await retriever.ainvoke(
            question, filter={"source": "employee_benefits_and_welfare_faq"}
        )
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
        is_in_faq = await check_faq_chain.ainvoke({"question": question, "context": context})
        if settings.retrieval_log:  # hybrid-search: FAQ에서 가져온 청크와 거리, LLM의 판정 — Yes면 FAQ만 읽고 답한다
            chunks = await scored(store, question, source="employee_benefits_and_welfare_faq")
            logger.info("retrieval", extra={"mode": "off", "step": "check_faq", "question": question, "verdict": is_in_faq, "chunks": chunks})
        return {
            "is_in_faq": is_in_faq == "Yes",
            "context": context if is_in_faq == "Yes" else [],
        }

    @tool
    async def get_document_name(question: str) -> str:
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
        document_name = await determine_document_chain.ainvoke({"question": question})
        if settings.retrieval_log:  # hybrid-search: LLM이 고른 문서 — 이 문서 안에서만 찾는다
            logger.info("retrieval", extra={"mode": "off", "step": "get_document_name", "question": question, "document": document_name})
        return document_name

    @tool
    async def retriever_tool(question: str, document_name: str) -> List[Document]:
        """Retrieve the document based on the question and document name."""
        context = await retriever.ainvoke(question, filter={"source": document_name})
        if settings.retrieval_log:  # hybrid-search: 그 문서 안에서 가져온 청크와 거리
            chunks = await scored(store, question, source=document_name)
            logger.info("retrieval", extra={"mode": "off", "step": "retriever_tool", "question": question, "document": document_name, "chunks": chunks})
        return context

    # hybrid-search: 켜면 'FAQ 확인 → 문서 고르기 → 그 문서 안에서 검색'이 '문서 전체에서 하이브리드 검색' 한 단계가 된다
    if settings.hybrid_search:
        hybrid = build_hybrid_retriever(store)
        scorer = build_scorer(settings)  # contextual-retrieval: RERANK=off면 None

        @tool
        async def search_documents(question: str) -> list[Document]:
            """Search all company documents, the FAQ included, for passages relevant to the question."""
            # EnsembleRetriever는 두 검색기의 결과를 합쳐서 최대 2 × TOP_K개를 돌려준다 → 앞에서부터 TOP_K개만 쓴다
            found = await hybrid.ainvoke(question)
            scores = await rerank_scores(scorer, question, found) if scorer else None  # 리랭커: 후보를 질문과 같이 다시 읽는다
            if settings.retrieval_log:  # 후보 청크마다 BM25 · dense 순위와 RRF 점수 (리랭커를 켰으면 그 점수도)
                rerank = dict(zip((doc.page_content for doc in found), scores, strict=True)) if scores else None
                logger.info("retrieval", extra={"mode": "hybrid", "step": "search_documents", "question": question, "rerank": settings.rerank, "chunks": await explain_hybrid(hybrid, store, question, rerank=rerank)})
            return (reorder(found, scores) if scores else found)[:TOP_K]

        tools = [search_documents]
    else:
        tools = [retriever_tool, check_faq, get_document_name]

    # online-eval: 지시문이 이 에이전트에 없는 도구를 부르면 서버를 띄우지 않는다. 다른 설정(HYBRID_SEARCH)에서 만든 후보를 띄운 것이라서다
    instructions = system_instructions(settings)
    absent = {"search_documents", "retriever_tool", "check_faq", "get_document_name"} - {t.name for t in tools}
    if called := sorted(name for name in absent if name in instructions):
        raise ValueError(f"지시문이 이 에이전트에 없는 도구를 부릅니다: {', '.join(called)} (HYBRID_SEARCH={settings.hybrid_search})")

    middleware = [keep_recent_turns(settings.history_turns)]  # prompt-caching
    if settings.routing:  # model-routing: 켜면 요청마다 난이도를 분류해서 쉬운 질문은 작은 모델이 답한다. 분류도 작은 모델이 한다
        middleware += route_by_task_type(settings.small_llm_model)
    if cache is not None:  # redis-cache: 대화의 첫 질문에 확인된 답이 캐시에 있으면 모델을 부르지 않고 그 답을 돌려준다
        middleware += [cache_lookup(cache, settings.cache_judge_model if settings.cache_judge else None)]

    return create_agent(
        model=llm,
        tools=tools,
        # prompt-caching: 도구 정의 + 이 프롬프트 = 모든 요청이 공유하는 앞부분. 참고 자료는 REFERENCE_BLOCK=true일 때만 붙인다
        system_prompt=instructions + ("\n\n" + REFERENCE if settings.reference_block else ""),
        middleware=middleware,
        checkpointer=checkpointer,  # conversation-memory: thread_id별로 대화(messages)를 저장하고, 다음 호출에 불러온다
    )
