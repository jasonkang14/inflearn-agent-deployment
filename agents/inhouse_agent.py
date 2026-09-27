"""사내 문서 Q&A 베이스라인 에이전트 (OpenAI 버전).

이전 강의(`inflearn-ai-agent-eval`)의 `inhouse_agent`를 그대로 가져왔습니다.
LLM은 OpenAI `gpt-4.1`을 사용합니다.
프롬프트 캐싱·모델 라우팅·Batch API 등 최적화를 적용하기 위한
기준선(baseline)입니다. 검색은 동일하게 OpenAI 임베딩 + Chroma를 사용합니다.
"""

# %%
from dotenv import load_dotenv

load_dotenv()

# %%
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# 메인 LLM: 베이스라인은 gpt-4.1 1개로 고정 (이 강의 7.2에서 gpt-4.1-mini로 라우팅)
llm = ChatOpenAI(model="gpt-4.1", max_tokens=4096)

# 임베딩 + 벡터 스토어는 이전 강의에서 만든 컬렉션을 재사용
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = Chroma(
    collection_name="inhouse-collection",
    embedding_function=embeddings,
    persist_directory="./inhouse_collection",
)
retriever = vector_store.as_retriever()

# %%
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_core.documents import Document
from pydantic import BaseModel


class CheckFaqResponse(BaseModel):
    is_in_faq: bool
    context: list[Document]


@tool
def check_faq(question: str) -> CheckFaqResponse:
    """Check if the question is in the FAQ.
    If the question is in the FAQ, return the context of the question.
    Otherwise, return an empty list.
    """
    context = retriever.invoke(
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
    is_in_faq = check_faq_chain.invoke({"question": question, "context": context})
    return {
        "is_in_faq": is_in_faq == "Yes",
        "context": context if is_in_faq == "Yes" else [],
    }


# %%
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


# %%
from typing import List


@tool
def retriever_tool(question: str, document_name: str) -> List[Document]:
    """Retrieve the document based on the question and document name."""
    context = retriever.invoke(question, filter={"source": document_name})
    return context


# %%
from langchain.agents import create_agent

SYSTEM_PROMPT = """You are an AI assistant that helps employees answer questions about company policies and procedures.
First use the `check_faq` tool to see if the question is in the FAQ. If it is, use the provided context to answer the question.
If the question is not in the FAQ, use the `get_document_name` tool to determine which document is most relevant to the question,
and then use the `retriever_tool` to retrieve
Use the tools provided to you to answer the user's question
Please provide a final answer to the user's question based on the information you have retrieved from your tool without adding any extra information.
Make sure not to mention anything that is not in the retrieved documents or the FAQ context in your final answer."""

agent = create_agent(
    model=llm,
    tools=[retriever_tool, check_faq, get_document_name],
    system_prompt=SYSTEM_PROMPT,
)
