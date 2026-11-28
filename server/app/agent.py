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
"""

from typing import List

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.config import Settings
from app.retrieval import build_vector_store

SYSTEM_PROMPT = """You are an AI assistant that helps employees answer questions about company policies and procedures.
First use the `check_faq` tool to see if the question is in the FAQ. If it is, use the provided context to answer the question.
If the question is not in the FAQ, use the `get_document_name` tool to determine which document is most relevant to the question,
and then use the `retriever_tool` to retrieve
Use the tools provided to you to answer the user's question
Please provide a final answer to the user's question based on the information you have retrieved from your tool without adding any extra information.
Make sure not to mention anything that is not in the retrieved documents or the FAQ context in your final answer."""


def create_inhouse_agent(settings: Settings, checkpointer: BaseCheckpointSaver):
    """에이전트를 조립해 반환한다. 도구·프롬프트는 원본과 같다. checkpointer = 대화 기록 저장소 (conversation-memory)."""
    llm = ChatOpenAI(model=settings.llm_model, use_responses_api=True, temperature=1)
    retriever = build_vector_store(settings).as_retriever()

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
        return document_name

    @tool
    async def retriever_tool(question: str, document_name: str) -> List[Document]:
        """Retrieve the document based on the question and document name."""
        context = await retriever.ainvoke(question, filter={"source": document_name})
        return context

    return create_agent(
        model=llm,
        tools=[retriever_tool, check_faq, get_document_name],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,  # conversation-memory: thread_id별로 대화(messages)를 저장하고, 다음 호출에 불러온다
    )
