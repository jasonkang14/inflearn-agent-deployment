"""9.2 — Contextual Retrieval: 청크 앞에 '문서 내 맥락' 한두 문장을 선주입해 재임베딩한다.

Anthropic의 Contextual Retrieval 기법: 각 청크가 문서 안에서 어떤 맥락인지 LLM(mini)으로 생성해 청크 앞에 붙인 뒤
임베딩한다. 배포 관점 포인트: 재임베딩은 **서비스 무중단**으로 별도 컬렉션(inhouse-contextual)에 만들고,
환경 변수(CHROMA_COLLECTION)만 바꿔 재기동하면 전환된다 — 검색 인덱스의 블루/그린 배포.

⚠️ 반드시 **대조군**과 함께 재라: `--no-context`는 같은 분할(1000/150)만 하고 맥락은 붙이지 않는다.
   사전 구축 컬렉션은 26청크(문서 단위에 가까운 굵은 청크)라, 개선분이 "맥락 문장" 때문인지 "재분할" 때문인지
   대조군 없이는 알 수 없다. (이 코퍼스에서 측정하면 대조군도 같은 점수가 나온다.)

    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/contextual_reindex.py                  # 맥락 선주입 → inhouse-contextual
    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/contextual_reindex.py --no-context --collection inhouse-rechunked   # 대조군
    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/retrieval_eval.py --collection inhouse-contextual   # recall 비교
    CHROMA_COLLECTION=inhouse-contextual docker compose up -d app                                        # 서비스 전환
"""

import argparse
import asyncio
import sys
import warnings

from dotenv import load_dotenv

from app.config import ROOT, get_settings

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from app.retrieval import build_vector_store, collection_count, load_chunks  # noqa: E402

CONTEXT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "사내 규정 문서의 한 조각(청크)이 문서 전체에서 어떤 맥락에 속하는지 한국어 1~2문장으로 요약한다. "
            "검색을 돕기 위한 설명이므로 문서명·주제·적용 대상을 명시하고, 청크에 없는 내용은 지어내지 않는다.",
        ),
        ("user", "<document name=\"{source}\">\n{document}\n</document>\n\n<chunk>\n{chunk}\n</chunk>\n\n이 청크의 맥락을 1~2문장으로:"),
    ]
)
CONCURRENCY = 8
DOC_CHARS = 4000  # 맥락 생성에 넣는 문서 앞부분 길이 — 이보다 긴 문서는 뒷부분 청크의 맥락이 약해진다


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="inhouse-contextual")
    ap.add_argument("--no-context", action="store_true", help="맥락 주입 없이 같은 분할만 색인 (대조군)")
    ap.add_argument("--dry-run", action="store_true", help="맥락 문장만 생성해 보고 색인은 하지 않음")
    ap.add_argument("--force", action="store_true", help="이미 있는 컬렉션을 지우고 다시 만든다 (재실행용)")
    args = ap.parse_args()

    settings = get_settings()
    # 블루/그린은 '새 이름에 만들고 → 확인 → 전환'이다. 이미 있는 컬렉션(특히 서비스가 쓰는 것)을 조용히 지우지 않는다 —
    # 확인은 LLM 비용을 쓰기 전에 한다.
    if not settings.chroma_host:  # 관리 스크립트가 서비스의 Chroma 서버가 아니라 로컬 파일을 열면 서버는 이 변경을 못 본다
        print(f"⚠️ CHROMA_HOST가 없어 로컬 파일({settings.chroma_persist_dir})을 엽니다 — compose의 Chroma를 고치려면 CHROMA_HOST=localhost CHROMA_PORT=8001")
    existing = collection_count(settings, args.collection) or 0  # 열지 않고 묻는다 — 열면 없는 이름도 빈 컬렉션이 생긴다
    if existing and not args.force and not args.dry_run:
        live = " — 지금 서비스가 쓰는 컬렉션(CHROMA_COLLECTION)입니다" if args.collection == settings.chroma_collection else ""
        print(f"컬렉션 {args.collection}에 이미 {existing}청크가 있습니다{live}. 지우고 다시 만들려면 --force")
        return 2
    chunks = load_chunks()
    docs_text = {p.stem: p.read_text(encoding="utf-8") for p in sorted((ROOT / "documents").glob("*.md"))}

    if args.no_context:
        print(f"대조군: 맥락 주입 없이 같은 분할(1000/150) {len(chunks)}청크 → {args.collection}" + (" (--dry-run: 색인하지 않음)" if args.dry_run else ""))
    else:
        print(f"청크 {len(chunks)}개에 맥락 문장을 생성합니다 (모델 {settings.small_llm_model})…")
        long_docs = sorted(k for k, v in docs_text.items() if len(v) > DOC_CHARS)
        if long_docs:
            print(f"⚠️ {DOC_CHARS}자보다 긴 문서 {len(long_docs)}개는 앞 {DOC_CHARS}자만 맥락으로 넣습니다: {', '.join(long_docs)}")
        chain = CONTEXT_PROMPT | ChatOpenAI(model=settings.small_llm_model, max_tokens=200) | StrOutputParser()
        sem = asyncio.Semaphore(CONCURRENCY)

        async def contextualize(d):
            async with sem:
                src = d.metadata["source"]
                return await chain.ainvoke({"source": src, "document": docs_text[src][:DOC_CHARS], "chunk": d.page_content})

        contexts = await asyncio.gather(*(contextualize(d) for d in chunks))
        for d, ctx in zip(chunks, contexts):
            d.page_content = f"{ctx.strip()}\n\n{d.page_content}"
        print(f"예시:\n---\n{chunks[0].page_content[:260]}\n---")

    if args.dry_run:
        return 0

    store = build_vector_store(settings, collection=args.collection)
    if existing:  # 여기 왔다면 --force — 지우고 새로
        store.delete_collection()
        store = build_vector_store(settings, collection=args.collection)
    store.add_documents(chunks)
    print(f"컬렉션 {args.collection}: {store._collection.count()}청크 색인 완료 (블루/그린 — 기존 컬렉션은 그대로)")
    print(f"\nrecall 비교: CHROMA_HOST=localhost CHROMA_PORT={settings.chroma_port} uv run python scripts/retrieval_eval.py --collection {args.collection}")
    print(f"서비스 전환: CHROMA_COLLECTION={args.collection} docker compose up -d app")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
