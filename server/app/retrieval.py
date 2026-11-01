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


def build_vector_store(settings: Settings) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음).

    Chroma는 열기만 해도 파일을 쓴다 → 커밋된 시드가 아니라 런타임 복사본을 연다(없으면 시드에서 한 번 복사).
    """
    if not Path(settings.chroma_persist_dir).exists():
        shutil.copytree(settings.chroma_seed_dir, settings.chroma_persist_dir)
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=OpenAIEmbeddings(model=settings.embedding_model),
        persist_directory=settings.chroma_persist_dir,
    )
