"""벡터DB 연결 (fastapi-server) — Chroma를 '호출할 때' 연다.

검색은 LangChain이 준다: 에이전트가 `build_vector_store(settings).as_retriever()`를 받아
도구 안에서 `retriever.invoke(question, filter={"source": ...})`로 부른다(원본 노트북과 같은 호출).
docker-compose에서 Chroma 서버 연결이, hybrid-search에서 문서 전체를 찾는 하이브리드 검색기가 이 파일에 추가된다.
"""

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

TOP_K = 4  # 검색해 올 청크 수 — 문서 안 검색(as_retriever의 기본값)과 같은 개수로 둔다


def build_vector_store(settings: Settings) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음)."""
    # docker-compose: 어디서 여는지만 다르다 — host와 persist_directory를 같이 주면 langchain-chroma가 ValueError를 낸다
    location = (
        {"host": settings.chroma_host, "port": settings.chroma_port} if settings.chroma_host else {"persist_directory": settings.chroma_persist_dir}
    )
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=OpenAIEmbeddings(model=settings.embedding_model),
        **location,
        # docker-image: 기본값은 컬렉션이 없으면 빈 것을 새로 만든다 → 볼륨을 잘못 붙여도 서버는 뜨고 틀린 답만 나온다. 기동에서 바로 실패시킨다.
        create_collection_if_not_exists=False,
    )


def two_char_tokens(text: str) -> list[str]:
    """BM25가 셀 낱말 — 공백을 뺀 글자를 두 개씩 묶는다("정산 기한" → 정산·산기·기한).

    BM25Retriever의 기본은 공백으로 자르는 것이다. 한국어는 조사가 붙어서 "정산은"과 "정산"이 다른 낱말이 된다.
    """
    text = "".join(text.split())
    return [text[i : i + 2] for i in range(len(text) - 1)]


def build_hybrid_retriever(store: Chroma, k: int = TOP_K) -> BaseRetriever:
    """키워드 검색(BM25)과 벡터 검색을 합친 검색기 (hybrid-search). 문서 전체에서 찾는다.

    BM25는 색인이 메모리에 있다 → 기동할 때 Chroma에서 청크를 전부 읽어 만든다. 청크가 바뀌면 서버를 다시 띄워야 한다.
    EnsembleRetriever는 두 검색기의 순위를 RRF(순위의 역수 합)로 합친다. 점수의 단위가 달라도 합칠 수 있다.
    """
    stored = store.get(include=["documents", "metadatas"])
    chunks = [Document(page_content=text, metadata=meta) for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)]
    keyword = BM25Retriever.from_documents(chunks, k=k, preprocess_func=two_char_tokens)
    dense = store.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(retrievers=[keyword, dense], weights=[0.5, 0.5])


def _chunk(doc: Document) -> dict:
    return {"source": doc.metadata["source"], "text": " ".join(doc.page_content.split())[:40]}  # 로그 한 줄에 들어가게 앞 40자만


async def scored(store: Chroma, question: str, k: int = TOP_K, source: str | None = None) -> list[dict]:
    """로그용 (hybrid-search) — 벡터 검색이 가져온 청크와 거리. 거리는 Chroma의 l2라 작을수록 가깝다."""
    found = await store.asimilarity_search_with_score(question, k=k, filter={"source": source} if source else None)
    return [{"rank": i, "distance": round(distance, 3), **_chunk(doc)} for i, (doc, distance) in enumerate(found, 1)]


async def explain_hybrid(hybrid: EnsembleRetriever, store: Chroma, question: str, k: int = TOP_K, rerank: dict[str, float] | None = None) -> list[dict]:
    """로그용 (hybrid-search) — 하이브리드가 청크를 고른 이유를 숫자로: 후보마다 BM25 순위·점수, dense 순위·거리, RRF 점수.

    순서는 EnsembleRetriever의 RRF가 매긴 그대로다(weighted_reciprocal_rank). RRF 점수 = 검색기마다 가중치 / (순위 + c)의 합.
    contextual-retrieval: rerank(청크 글 → 리랭커 점수)를 주면 그 점수로 다시 줄 세운다. RRF 순위는 rrf_rank로 남는다.
    """
    keyword = hybrid.retrievers[0]
    bm25_docs = keyword.invoke(question)  # 하이브리드 안에서와 같은 호출 — 메모리 안에서 글자만 세니 공짜다
    bm25 = dict(zip((d.page_content for d in keyword.docs), keyword.vectorizer.get_scores(keyword.preprocess_func(question)), strict=True))
    dense_found = await store.asimilarity_search_with_score(question, k=k)  # 거리를 보려고 한 번 더 찾는다 — 로그를 켰을 때만
    dense_docs = [doc for doc, _ in dense_found]
    distance = {doc.page_content: d for doc, d in dense_found}
    ranks = [{doc.page_content: i for i, doc in enumerate(docs, 1)} for docs in (bm25_docs, dense_docs)]
    fused = hybrid.weighted_reciprocal_rank([bm25_docs, dense_docs])
    rows = []
    for final, doc in enumerate(fused, 1):
        bm25_rank, dense_rank = (r.get(doc.page_content) for r in ranks)  # 그 검색기의 4등 안에 없으면 None
        rrf = sum(w / (r + hybrid.c) for w, r in zip(hybrid.weights, (bm25_rank, dense_rank), strict=True) if r)
        rows.append({
            "rank": final, "kept": final <= k, "rrf": round(rrf, 5),
            "bm25_rank": bm25_rank, "bm25": round(float(bm25[doc.page_content]), 2),
            "dense_rank": dense_rank, "distance": round(distance[doc.page_content], 3) if dense_rank else None,
            **_chunk(doc),
        })
    if rerank is not None:  # 리랭커가 매긴 점수 순서로 — 점수가 같으면 RRF 순서 그대로 (app/rerank.py의 reorder와 같다)
        scores = [rerank[doc.page_content] for doc in fused]
        rows = [row | {"rrf_rank": row["rank"], "rerank": round(score, 4)} for score, row in sorted(zip(scores, rows, strict=True), key=lambda pair: -pair[0])]
        rows = [row | {"rank": final, "kept": final <= k} for final, row in enumerate(rows, 1)]
    return rows
