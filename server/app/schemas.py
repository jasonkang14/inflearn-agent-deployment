"""요청/응답 스키마 (fastapi-server). 이후 회차에서 필드가 하나씩 늘어난다.

응답은 답과 `run_id`뿐이다. 토큰·비용·지연은 응답에 싣지 않는다 — LangSmith가 run_id의 트레이스에서
계산한 값을 읽는다(notebook-demo 노트북과 같은 방식).
"""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="사용자 질문")
    # conversation-memory: 안 보내면 새 대화(서버가 새 id를 만든다). UUID만 받는다 — 아무 문자열이나 저장소 키가 되지 않게(형식이 틀리면 422)
    session_id: UUID | None = Field(default=None, description="이어 갈 대화의 id — 지난 응답의 session_id를 그대로 보낸다")


class ChatResponse(BaseModel):
    answer: str
    session_id: UUID = Field(description="이 대화의 id (conversation-memory) — 클라이언트가 기억했다가 다음 요청에 보낸다")
    run_id: UUID = Field(description="이 요청의 LangSmith 트레이스 id — 토큰·비용·지연은 이 런에서 읽는다")
    cached: bool = Field(default=False, description="캐시에 있던 답인가 (redis-cache) — 누가 맞다고 확인해서 넣어 둔 답")


class FeedbackRequest(BaseModel):
    """답 평가 (redis-cache). 질문과 답은 받지 않는다 — 서버가 session_id로 저장해 둔 대화에서 꺼낸다."""

    session_id: UUID = Field(description="평가하는 대화의 id")
    helpful: bool = Field(description="👍면 true, 👎면 false")


class FeedbackResponse(BaseModel):
    cache: Literal["stored", "removed", "unchanged"] = Field(description="캐시에 일어난 일 — 넣었다 · 지웠다 · 그대로다")


class Message(BaseModel):
    """대화 기록의 말풍선 하나 (conversation-memory) — 화면에 그릴 것만: 사람의 질문과 에이전트의 최종 답."""

    role: Literal["user", "assistant"]
    content: str
