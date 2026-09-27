"""검색 계층 (2.1) — 벡터DB 연결과 `search(question, source)` 함수.

에이전트 도구는 "질문 + 문서명(source)"으로 검색한다. 도구가 검색 구현(Chroma인지,
로컬 파일인지 서버인지, dense인지 하이브리드인지)을 몰라도 되도록 함수 하나로 경계를 긋는다.
5.1 Chroma 서버(HttpClient) 연결 · 9.1 하이브리드 검색이 이 파일에 추가된다.

9.1: 에이전트의 도구는 source(문서명)로 필터링해 검색한다. BM25는 메타데이터 필터를 지원하지 않으므로
문서(source)별로 BM25 인덱스를 만들어 dense(필터 적용)와 EnsembleRetriever로 결합한다.
재순위(rerank)는 서비스 기본 경로에 넣지 않았다 — 이 코퍼스에서 측정하면(scripts/retrieval_eval.py --rerank)
오히려 recall이 떨어지고, 한국어를 읽는 재순위 모델(MultiBERT-L-12)은 첫 실행에 103MB(압축) 다운로드 + 메모리를 얹는다
(영어 전용 TinyBERT는 3.4MB). 이득인지는 반드시 측정으로 판단.
"""

import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import ROOT, Settings


def ensure_local_store(settings: Settings) -> str:
    """런타임 복사본(data/chroma)이 없으면 시드(inhouse_collection)에서 복사한다."""
    dst = Path(settings.chroma_persist_dir)
    if not dst.exists():
        src = Path(settings.chroma_seed_dir)
        if not src.exists():
            raise FileNotFoundError(f"벡터DB 시드가 없습니다: {src}")
        shutil.copytree(src, dst)
    return str(dst)


def get_chroma_client(settings: Settings, retries: int = 30, wait_s: float = 1.0):
    """5.1/5.2: Chroma 서버 클라이언트. 컨테이너가 앱보다 늦게 뜰 수 있으니 잠깐 재시도한다
    (chroma 이미지엔 curl·wget·python이 없어 HTTP healthcheck를 그냥은 못 건다 — 그래서 앱 쪽에서 재시도)."""
    import chromadb

    last: Exception | None = None
    for _ in range(retries):
        try:
            return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        except Exception as exc:  # 연결 거부 등
            last = exc
            time.sleep(wait_s)
    raise RuntimeError(f"Chroma 서버({settings.chroma_host}:{settings.chroma_port})에 연결할 수 없습니다: {last}")


def build_vector_store(settings: Settings, collection: str | None = None) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음).

    - 로컬(2.1~): persist 디렉토리(런타임 복사본)를 프로세스 안에서 연다
    - 컨테이너(5.1~): CHROMA_HOST 가 지정되면 Chroma 서버에 HTTP로 붙는다 — 워커가 몇 개든 안전하게 공유
    - collection(9.2~): 재색인·버전 관리 스크립트가 다른 컬렉션을 열 때 (기본은 settings.chroma_collection)
    """
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    name = collection or settings.chroma_collection
    if settings.chroma_host:
        return Chroma(client=get_chroma_client(settings), collection_name=name, embedding_function=embeddings)
    return Chroma(collection_name=name, embedding_function=embeddings, persist_directory=ensure_local_store(settings))


def collection_count(settings: Settings, name: str) -> int | None:
    """9.2: 컬렉션을 '만들지 않고' 들여다본다 — 없으면 None.

    Chroma(collection_name=…)로 열면 없는 이름도 빈 컬렉션이 생긴다(확인만 하려다 흔적이 남는다) → 클라이언트에게 묻는다.
    """
    import chromadb
    from chromadb.errors import NotFoundError

    client = get_chroma_client(settings) if settings.chroma_host else chromadb.PersistentClient(ensure_local_store(settings))
    try:
        return client.get_collection(name).count()
    except NotFoundError:
        return None


def load_chunks(documents_dir: Path | None = None) -> list[Document]:
    """9.1: BM25 인덱스용 청크. 원문(documents/*.md)을 1000/150으로 쪼개 source 메타데이터를 붙인다.
    (dense 쪽은 이전 강의에서 만든 컬렉션을 그대로 쓴다 — 두 검색기의 청크 경계는 다르다)"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs: list[Document] = []
    for path in sorted((documents_dir or ROOT / "documents").glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            docs.append(Document(page_content=chunk, metadata={"source": path.stem}))
    return docs


def build_search(settings: Settings, vector_store: Chroma):
    """search(question, source) -> list[Document] 함수를 만든다. 플래그 하나로 Before/After를 비교하는 지점."""
    dense = vector_store.as_retriever(search_kwargs={"k": 4})

    if not settings.hybrid_search:

        def search(question: str, source: str) -> list[Document]:
            return dense.invoke(question, filter={"source": source})

        return search

    # --- 9.1: source별 BM25 + dense 앙상블 (무거운 BM25 인덱스는 기동 시 한 번만 만든다) ---
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.retrievers import BM25Retriever

    by_source: dict[str, list[Document]] = {}
    for c in load_chunks():
        by_source.setdefault(c.metadata["source"], []).append(c)

    retrievers: dict[str, EnsembleRetriever] = {}
    for source, source_chunks in by_source.items():
        bm25 = BM25Retriever.from_documents(source_chunks)
        bm25.k = 4
        dense_filtered = vector_store.as_retriever(search_kwargs={"k": 4, "filter": {"source": source}})
        retrievers[source] = EnsembleRetriever(retrievers=[bm25, dense_filtered], weights=[0.4, 0.6])

    def search(question: str, source: str) -> list[Document]:
        retriever = retrievers.get(source)
        if retriever is None:  # 미등록 문서명 → dense 폴백
            return dense.invoke(question, filter={"source": source})
        return retriever.invoke(question)

    return search
