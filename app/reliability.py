"""10.1 — 신뢰성: 재시도(지수 백오프) · 모델 폴백 · 장애 주입(수업용).

동시 부하가 걸리면 프로바이더가 429(rate limit)를 던진다. 로컬에서 진짜 429를 만들기는 어려우니
**장애 주입**(FAULT_INJECT=rate_limit:0.5 → 주 모델 호출의 50%가 429)으로 같은 예외를 재현해 수리 전/후를 비교한다.

⚠️ 노트북 방식 `llm.with_retry(...).with_fallbacks([backup])`을 `create_agent(model=...)`에 넘기면
**생성은 성공하고 첫 요청에서 터진다**: `'RunnableRetry' object has no attribute 'bind_tools'`.
도구를 쓰는 에이전트는 모델에 bind_tools를 호출하는데, 감싼 Runnable에는 그 메서드가 없기 때문이다.
LangChain 1.x에서는 **미들웨어**(ModelRetryMiddleware / ModelFallbackMiddleware)로 붙인다.
(재현: scripts/fallback_demo.py --naive)
"""

import random

import httpx
import openai
from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings


def make_rate_limit_error() -> openai.RateLimitError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(429, request=request, json={"error": {"message": "injected rate limit"}})
    return openai.RateLimitError("injected rate limit", response=response, body=None)


class FaultInjector:
    """지정 확률로 429를 던지는 래퍼 (수업용). 실제 서비스 코드에는 없어야 한다."""

    def __init__(self, spec: str | None):
        self.kind, self.p = None, 0.0
        if spec:  # 설정 오타는 기동 시 에러 — 조용히 '항상 실패'나 '절대 안 실패'가 되면 수리 전/후 비교가 무의미해진다
            kind, _, p = spec.partition(":")
            if kind != "rate_limit":
                raise ValueError(f"FAULT_INJECT 종류를 모릅니다: {kind!r} (지원: rate_limit, 예: rate_limit:0.5)")
            try:
                self.kind, self.p = kind, (float(p) if p else 1.0)
            except ValueError:
                raise ValueError(f"FAULT_INJECT 확률이 숫자가 아닙니다: {p!r} (예: rate_limit:0.5)") from None
            if not 0.0 <= self.p <= 1.0:
                raise ValueError(f"FAULT_INJECT 확률은 0~1: {self.p}")

    def maybe_raise(self) -> None:
        if self.kind == "rate_limit" and random.random() < self.p:
            raise make_rate_limit_error()

    def wrap(self, llm: BaseChatModel) -> BaseChatModel:
        """주 모델의 비동기 호출(ainvoke·astream 경로)에만 장애를 끼운다. 폴백 모델은 감싸지 않는다."""
        if not self.kind:
            return llm
        original_agenerate, original_astream = llm._agenerate, llm._astream

        async def flaky_agenerate(*args, **kwargs):
            self.maybe_raise()
            return await original_agenerate(*args, **kwargs)

        async def flaky_astream(*args, **kwargs):
            self.maybe_raise()
            async for chunk in original_astream(*args, **kwargs):
                yield chunk

        llm._agenerate = flaky_agenerate  # type: ignore[method-assign]
        llm._astream = flaky_astream  # type: ignore[method-assign]
        return llm


RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)


def reliability_middleware(settings: Settings, backup: BaseChatModel) -> list:
    """재시도(지수 백오프 + 지터) → 그래도 안 되면 **다른 모델**로 폴백.

    미들웨어 목록의 첫 항목이 가장 바깥이다: [Fallback, Retry] = fallback(retry(model)) →
    주 모델을 백오프하며 재시도하고, 다 실패하면(on_failure="error") 폴백이 그 예외를 받아 백업 모델로 넘긴다.
    (순서를 바꾸면 첫 실패에 바로 폴백해 재시도가 무의미해지고, on_failure="continue"면 예외 대신
    에러 문구 AIMessage가 반환돼 폴백이 발동하지 않는다.)
    """
    from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware

    if not settings.fallbacks:
        return []
    return [
        ModelFallbackMiddleware(backup),
        ModelRetryMiddleware(
            max_retries=settings.retry_attempts,
            retry_on=RETRYABLE,
            on_failure="error",
            backoff_factor=2.0,
            initial_delay=0.5,
            jitter=True,
        ),
    ]
