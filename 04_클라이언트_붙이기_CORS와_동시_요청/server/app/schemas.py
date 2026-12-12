"""요청/응답 스키마 (fastapi-server). 이후 회차에서 필드가 하나씩 늘어난다.

응답은 답과 `run_id`뿐이다. 토큰·비용·지연은 응답에 싣지 않는다 — LangSmith가 run_id의 트레이스에서
계산한 값을 읽는다(notebook-demo 노트북과 같은 방식).
"""

from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="사용자 질문")


class ChatResponse(BaseModel):
    answer: str
    run_id: UUID = Field(description="이 요청의 LangSmith 트레이스 id — 토큰·비용·지연은 이 런에서 읽는다")
