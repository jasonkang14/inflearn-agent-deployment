"""리랭커 (contextual-retrieval) — 하이브리드 후보를 질문과 같이 다시 읽고 점수를 매긴다. RERANK=llm|cross-encoder일 때만 쓴다.

RRF는 두 검색기의 순위만 더한다. 글을 읽지 않으니 순위가 같으면 가리지 못한다(19번 법인카드: 정답 청크와 제15조 청크가 0.01601로 같다).
리랭커는 질문과 청크를 한 쌍으로 읽는다. 둘 다 청크에 적힌 글(page_content)만 읽는다 — 제목이 메타데이터에만 있으면 리랭커도 모른다.

- llm: 작은 모델(small_llm_model)이 후보 전부를 한 번에 읽고 후보마다 0~10점을 준다. 요청마다 모델 호출이 하나 늘어난다.
- cross-encoder: 리랭커 전용 모델 bge-reranker-v2-m3(여러 언어, Apache-2.0)을 ONNX로 CPU에서 돌린다. 처음 켤 때 약 570MB를 받는다.
- 점수가 같으면 RRF 순서를 그대로 둔다(정렬이 원래 순서를 지킨다). 점수를 못 받으면 RRF 순서 그대로 간다.
"""

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger("app.retrieval")

# 질문 하나와 후보 청크들을 받아, 후보마다 점수를 같은 순서로 돌려준다. 클수록 질문에 맞다고 본 것이다
Scorer = Callable[[str, list[Document]], Awaitable[list[float]]]

# onnx-community가 ONNX로 바꿔 둔 bge-reranker-v2-m3. fastembed 기본 목록의 여러 언어 모델(jina v2)은 비상업 라이선스라 쓰지 않는다
CROSS_ENCODER = "onnx-community/bge-reranker-v2-m3-ONNX"
CROSS_ENCODER_FILE = "onnx/model_int8.onnx"  # 8비트로 줄인 파일 — 원본(2.3GB)의 4분의 1


class Relevance(BaseModel):
    scores: list[int] = Field(description="one score from 0 to 10 per passage, in the order the passages were given")


RERANK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You rerank search results for a company-policy Q&A service.
Read the QUESTION and every numbered PASSAGE. Score each passage from 0 to 10 for how well it answers the QUESTION:
10 = it states the answer, 5 = same topic but does not answer it, 0 = unrelated.
Judge by meaning, not by shared words. Return exactly one score per passage, in passage order.""",
        ),
        ("user", "QUESTION: {question}\n\n{passages}"),
    ]
)


def _llm_scorer(settings: Settings) -> Scorer:
    # 순위만 매기면 되니 길게 생각하지 않게 한다 (reasoning effort low)
    chain = RERANK_PROMPT | ChatOpenAI(model=settings.small_llm_model, use_responses_api=True, temperature=1, reasoning_effort="low").with_structured_output(Relevance)

    async def score(question: str, docs: list[Document]) -> list[float]:
        passages = "\n\n".join(f"PASSAGE {i}:\n{doc.page_content}" for i, doc in enumerate(docs, 1))
        relevance = await chain.ainvoke({"question": question, "passages": passages})
        if len(relevance.scores) != len(docs):  # 점수 개수가 틀리면 어느 점수가 어느 청크인지 모른다
            raise ValueError(f"{len(docs)}개 후보에 점수 {len(relevance.scores)}개")
        return [float(s) for s in relevance.scores]

    return score


def _cross_encoder_scorer(settings: Settings) -> Scorer:
    from fastembed.common.model_description import ModelSource  # 켰을 때만 불러온다
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    if CROSS_ENCODER not in {m["model"] for m in TextCrossEncoder.list_supported_models()}:
        TextCrossEncoder.add_custom_model(model=CROSS_ENCODER, sources=ModelSource(hf=CROSS_ENCODER), model_file=CROSS_ENCODER_FILE, license="apache-2.0", size_in_gb=0.57)
    model = TextCrossEncoder(CROSS_ENCODER, cache_dir=settings.rerank_cache_dir)  # 없으면 여기서 받는다 — 서버 기동이 그만큼 늦다

    def run(question: str, docs: list[Document]) -> list[float]:
        # 하나씩 읽는다 — 8개를 한 묶음으로 읽으면 긴 청크(약 1천 토큰) 탓에 메모리를 2GB 넘게 더 써서 4GB VM에서 서버가 죽었다
        logits = model.rerank(question, [doc.page_content for doc in docs], batch_size=1)
        return [1 / (1 + math.exp(-x)) for x in logits]  # 0~1로 — 모델 카드의 normalize와 같은 시그모이드

    async def score(question: str, docs: list[Document]) -> list[float]:
        return await asyncio.to_thread(run, question, docs)  # CPU 계산이라 스레드에서 — 그동안 다른 요청이 멈추지 않게

    return score


def build_scorer(settings: Settings) -> Scorer | None:
    """RERANK 값에 맞는 점수 함수. off면 None — 리랭커 없이 RRF 순서를 그대로 쓴다."""
    if settings.rerank == "llm":
        return _llm_scorer(settings)
    if settings.rerank == "cross-encoder":
        return _cross_encoder_scorer(settings)
    return None


@traceable(run_type="retriever", name="Rerank")  # 트레이스에 리랭커가 걸린 시간을 남긴다
async def rerank_scores(scorer: Scorer, question: str, docs: list[Document]) -> list[float] | None:
    """후보마다 리랭커 점수. 못 받으면 None — 부르는 쪽은 RRF 순서를 그대로 쓴다."""
    try:
        return await scorer(question, docs)
    except (OpenAIError, ValueError) as exc:
        logger.warning("rerank failed", extra={"error": type(exc).__name__, "question": question})
        return None


def reorder(docs: list[Document], scores: list[float]) -> list[Document]:
    """점수가 높은 순서로. 점수가 같으면 RRF 순서를 지킨다(sorted는 원래 순서를 바꾸지 않는다)."""
    return [doc for _, doc in sorted(zip(scores, docs, strict=True), key=lambda pair: -pair[0])]
