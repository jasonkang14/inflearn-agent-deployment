"""8.1 — 시맨틱 캐시: 의미가 비슷한 질문이면 저장된 답을 즉시 돌려준다 (LLM 호출 자체를 건너뛴다).

프롬프트 캐시(7.1)가 1층(입력 토큰 할인)이라면, 시맨틱 캐시는 2층(추론 생략)이다.
- memory : 프로세스 안에 산다 → 워커가 2개면 캐시도 2개(**콜드 캐시 2개**) — 8.1의 고장
- redis  : 워커 밖에 산다 → 워커·사용자·재시작을 가로질러 공유 — 수리

설계 결정 (전부 측정으로 확인한 것):
- **세션의 첫 질문에만** 적용한다. 후속 질문("해외 출장이면요?")은 대화 맥락에 의존해 텍스트만으로 매칭하면 오적중이 난다.
  "세션 없는 요청만"으로 정의하면 session_id를 미리 만들어 보내는 클라이언트(uuid를 직접 만드는 앱·스크립트)는 첫 질문도 못 쓴다.
- 적중해도 세션에는 대화를 기록한다(app/chat_service.remember_cached_turn) — 안 그러면 후속 질문이 맥락을 잃는다.
- 임계값은 "균형점"이 아니라 한계다: 이 코퍼스에서는 오적중("해외 출장" ↔ "국내 출장" 0.887)이 정상 패러프레이즈 최고치(0.883)보다
  높아 어떤 임계값도 둘을 가르지 못한다 (scripts/cache_sweep.py). 캐시 범위를 좁히는 것이 답이다.
- 구현은 강의 규모에 맞게 단순하다: 임베딩을 저장하고 전수 코사인 비교(실측: 100건 30ms · 1,000건 0.28s/조회). 운영 규모라면 RedisVL 벡터 인덱스.
"""

import json
import uuid

import numpy as np
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

KEY_PREFIX = "qa-cache:"


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


class SemanticCache:
    """공통 인터페이스. get() → (적중 항목 | None, 최고 유사도)."""

    def __init__(self, settings: Settings):
        self.embeddings = OpenAIEmbeddings(model=settings.embedding_model)
        self.threshold = settings.semantic_cache_threshold  # 코사인 유사도 기준 (1.0 = 동일 질문). 높일수록 보수적

    async def _embed(self, text: str) -> np.ndarray:
        vec = await self.embeddings.aembed_query(text)
        return np.array(vec, dtype=np.float32)  # OpenAI 임베딩은 단위 벡터 → 내적 = 코사인

    async def get(self, question: str) -> tuple[dict | None, float]:
        raise NotImplementedError

    async def add(self, question: str, answer: str, sources: list[str] | None = None) -> None:
        raise NotImplementedError

    def _pick(self, query: np.ndarray, candidates) -> tuple[dict | None, float]:
        best, best_sim = None, -1.0
        for vec, payload in candidates:
            sim = float(query @ vec)
            if sim > best_sim:
                best_sim, best = sim, payload
        if best is not None and best_sim >= self.threshold:
            return {**best, "similarity": round(min(best_sim, 1.0), 3)}, best_sim  # 부동소수점 오차로 1.001이 나올 수 있다
        return None, max(best_sim, 0.0)


class InProcessSemanticCache(SemanticCache):
    """8.1 전반부: 프로세스 메모리. 워커가 2개면 캐시도 2개 → 같은 질문을 워커마다 한 번씩 놓친다."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.entries: list[tuple[np.ndarray, dict]] = []

    async def get(self, question: str) -> tuple[dict | None, float]:
        if not self.entries:
            return None, 0.0
        return self._pick(await self._embed(question), self.entries)

    async def add(self, question: str, answer: str, sources: list[str] | None = None) -> None:
        self.entries.append((await self._embed(question), {"question": question, "answer": answer, "sources": sources or []}))


class RedisSemanticCache(SemanticCache):
    """8.1 후반부: Redis 공유 캐시 — 항목마다 해시 하나(vec·question·answer·sources)."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        import redis.asyncio as aioredis

        self.redis = aioredis.from_url(settings.redis_url)

    async def get(self, question: str) -> tuple[dict | None, float]:
        candidates = []
        async for key in self.redis.scan_iter(f"{KEY_PREFIX}*"):
            entry = await self.redis.hgetall(key)
            candidates.append(
                (
                    np.frombuffer(entry[b"vec"], dtype=np.float32),
                    {
                        "question": entry[b"question"].decode(),
                        "answer": entry[b"answer"].decode(),
                        "sources": json.loads(entry.get(b"sources", b"[]")),
                    },
                )
            )
        if not candidates:
            return None, 0.0
        return self._pick(await self._embed(question), candidates)

    async def add(self, question: str, answer: str, sources: list[str] | None = None) -> None:
        vec = await self._embed(question)
        await self.redis.hset(
            f"{KEY_PREFIX}{uuid.uuid4().hex}",
            mapping={
                "vec": vec.tobytes(),
                "question": question,
                "answer": answer,
                "sources": json.dumps(sources or [], ensure_ascii=False),
            },
        )


def build_cache(settings: Settings) -> SemanticCache | None:
    if settings.semantic_cache == "memory":
        return InProcessSemanticCache(settings)
    if settings.semantic_cache == "redis":
        return RedisSemanticCache(settings)
    return None
