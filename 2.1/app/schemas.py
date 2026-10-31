"""요청/응답 스키마 (2.1). 이후 회차에서 필드가 하나씩 늘어난다.

응답에 usage(토큰)·sources(사용 문서)·run_id를 함께 내려준다. usage는 LangChain이 모아 준
`UsageMetadata` 그대로 싣는다 — 토큰을 담는 클래스를 따로 만들지 않는다.
비용(USD)·지연은 응답에 없다: LangSmith가 run_id의 트레이스에서 계산한 값을 읽는다(1.1 노트북과 같은 방식).
"""

from uuid import UUID

from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="사용자 질문")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list, description="답변에 사용된 문서(source) 목록")
    usage: UsageMetadata  # 이 요청의 LLM 호출 전부(도구 안의 LLM까지)를 합친 토큰 — 7.1에서 input_token_details.cache_read를 본다
    model: str
    run_id: UUID = Field(description="이 요청의 LangSmith 트레이스 id — 비용·지연은 이 런에서 읽는다")
