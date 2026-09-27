"""검색 계층 (2.1) — 벡터DB 연결과 `search(question, source)` 함수.

에이전트 도구는 "질문 + 문서명(source)"으로 검색한다. 도구가 검색 구현(Chroma인지,
로컬 파일인지 서버인지, dense인지 하이브리드인지)을 몰라도 되도록 함수 하나로 경계를 긋는다.
5.1 Chroma 서버(HttpClient) 연결 · 9.1 하이브리드 검색이 이 파일에 추가된다.
"""

import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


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


def build_vector_store(settings: Settings) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음).

    - 로컬(2.1~): persist 디렉토리(런타임 복사본)를 프로세스 안에서 연다
    - 컨테이너(5.1~): CHROMA_HOST 가 지정되면 Chroma 서버에 HTTP로 붙는다 — 워커가 몇 개든 안전하게 공유
    """
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    if settings.chroma_host:
        return Chroma(
            client=get_chroma_client(settings),
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
        )
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=ensure_local_store(settings),
    )


def build_search(settings: Settings, vector_store: Chroma):
    """search(question, source) -> list[Document] 함수를 만든다."""
    dense = vector_store.as_retriever(search_kwargs={"k": 4})

    def search(question: str, source: str) -> list[Document]:
        return dense.invoke(question, filter={"source": source})

    return search
