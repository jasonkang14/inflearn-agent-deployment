"""벡터DB 연결 (2.1) — Chroma를 '호출할 때' 연다.

검색은 LangChain이 준다: 에이전트가 `build_vector_store(settings).as_retriever()`를 받아
도구 안에서 `retriever.invoke(question, filter={"source": ...})`로 부른다(원본 노트북과 같은 호출).
5.1에서 Chroma 서버(HttpClient) 연결이, 9.1에서 문서별 하이브리드 검색이 이 파일에 추가된다.
"""

import shutil
from pathlib import Path

from langchain_chroma import Chroma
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


def build_vector_store(settings: Settings) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음)."""
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=ensure_local_store(settings),
    )

