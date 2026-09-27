"""요청/응답 스키마 (2.1). 이후 회차에서 필드가 하나씩 늘어난다.

응답에 usage(토큰)·sources(사용 문서)·cost_usd·latency_s를 함께 내려준다:
운영에서 요청별 비용을 추적하고(6장), 평가 하네스가 API 경계에서
정확도·recall을 측정(6.2)할 수 있게 하는 실무 패턴이다.
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="사용자 질문")
    # 3.1: 안 보내면 서버가 새 세션을 발급한다 = 요청마다 기억이 없는 API
    session_id: str | None = Field(default=None, max_length=128, description="대화 세션 ID (checkpointer thread_id) — 그대로 DB 키가 되므로 길이 제한")


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0  # 7.1 프롬프트 캐싱 검증용
    models: list[str] = []  # 7.2: 이 요청에서 실제로 호출된 모델들 (도구 내부 LLM까지 mini인지 증명)


class ChatResponse(BaseModel):
    answer: str
    session_id: str  # 3.1: 클라이언트는 이 값을 기억해 다음 요청에 되돌려준다
    sources: list[str] = Field(default_factory=list, description="답변에 사용된 문서(source) 목록")
    usage: Usage
    cost_usd: float
    latency_s: float
    model: str
    request_id: str | None = None  # 6.1: 응답 ↔ 로그 ↔ 트레이스를 잇는 열쇠
    worker_pid: int | None = None  # 6.1/8.1: 어느 워커가 답했나
    difficulty: str | None = None  # 7.2: 라우팅 결과 (simple → mini, complex → gpt-4.1)
    cache_hit: bool = False  # 8.1: 시맨틱 캐시 적중 (LLM 호출 생략, cost_usd=0)
    cache_similarity: float | None = None  # 8.1: 최고 유사도 (적중이면 임계값 이상, 미스면 그 아래)


class ErrorDetail(BaseModel):
    type: str
    message: str
    details: list | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class MessageOut(BaseModel):
    role: str  # user | assistant
    content: str


class SessionMessages(BaseModel):
    """3.2: 대화 기록 조회 응답 — 클라이언트가 새로고침 후 화면을 복원하는 데 쓴다."""

    session_id: str
    messages: list[MessageOut]
