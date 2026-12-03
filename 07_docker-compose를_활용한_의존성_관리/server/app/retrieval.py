"""벡터DB 연결 (fastapi-server) — Chroma를 '호출할 때' 연다.

검색은 LangChain이 준다: 에이전트가 `build_vector_store(settings).as_retriever()`를 받아
도구 안에서 `retriever.invoke(question, filter={"source": ...})`로 부른다(원본 노트북과 같은 호출).
docker-compose에서 Chroma 서버 연결이, hybrid-search에서 문서별 하이브리드 검색이 이 파일에 추가된다.
"""

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


def build_vector_store(settings: Settings) -> Chroma:
    """Chroma 연결 — 호출할 때만 열린다 (import 부작용 없음)."""
    # docker-compose: 어디서 여는지만 다르다 — host와 persist_directory를 같이 주면 langchain-chroma가 ValueError를 낸다
    location = {"host": settings.chroma_host} if settings.chroma_host else {"persist_directory": settings.chroma_persist_dir}
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=OpenAIEmbeddings(model=settings.embedding_model),
        **location,
        # docker-image: 기본값은 컬렉션이 없으면 빈 것을 새로 만든다 → 볼륨을 잘못 붙여도 서버는 뜨고 틀린 답만 나온다. 기동에서 바로 실패시킨다.
        create_collection_if_not_exists=False,
    )
