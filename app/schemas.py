"""요청/응답 스키마 (2.1). 이후 회차에서 필드가 하나씩 늘어난다.

응답에 usage(토큰)·sources(사용 문서)·cost_usd·latency_s를 함께 내려준다:
운영에서 요청별 비용을 추적하고(6장), 평가 하네스가 API 경계에서
정확도·recall을 측정(6.2)할 수 있게 하는 실무 패턴이다.
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="사용자 질문")


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0  # 7.1 프롬프트 캐싱 검증용 (같은 프롬프트를 반복하면 >0 — 7.1에서 의도적으로 키운다)


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list, description="답변에 사용된 문서(source) 목록")
    usage: Usage
    cost_usd: float
    latency_s: float
    model: str


class ErrorDetail(BaseModel):
    type: str
    message: str
    details: list | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
