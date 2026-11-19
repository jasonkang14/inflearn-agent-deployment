"""청크에 맥락을 붙여 새 컬렉션에 다시 색인한다 (contextual-retrieval) — Contextual Retrieval.

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/contextual_reindex.py inhouse-control --no-context   # 대조군: 같은 청크를 아무것도 붙이지 않고 색인한다
    uv run python scripts/contextual_reindex.py inhouse-headings --headings    # 메타데이터에 있는 제목(문서 · 장 · 조)만 붙인다 — LLM을 부르지 않는다
    uv run python scripts/contextual_reindex.py inhouse-contextual             # 청크마다 LLM이 쓴 맥락 한두 문장을 붙인다

지금 컬렉션의 청크를 그대로 읽어 와서, 청크마다 "이 청크는 어느 문서의 어느 조항에 있던 내용인가"를 앞에 붙여서 임베딩한다.
LLM에게 그 문장을 쓰게 하는 것이 Anthropic이 Contextual Retrieval이라는 이름으로 소개한 방법이다.

- 서비스가 쓰는 컬렉션은 건드리지 않는다. 새 이름의 컬렉션에 만들고, 잰 다음에, 서비스의 CHROMA_COLLECTION을 바꿔서 옮겨 탄다.
- 대조군을 같이 만든다. 같은 청크를 같은 스크립트로 색인하고 붙이는 글만 다르게 한다 → 컬렉션끼리의 차이는 붙인 글뿐이다.
"""

import argparse
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 색인 작업의 호출이 서비스 트레이스 사이에 섞이지 않게 (스코어보드와 같은 이유)
os.environ.setdefault("CHROMA_HOST", "localhost")  # compose가 이 컴퓨터에만 열어 둔 Chroma 서버 (hybrid-search) — 앱이 보는 것과 같은 DB
os.environ.setdefault("CHROMA_PORT", "8001")

# 임베딩 모델 · 작은 모델 · 지금 컬렉션의 이름은 서비스의 설정에서 읽는다 — 질문을 임베딩하는 모델과 청크를 임베딩하는 모델이 달라지지 않게
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.config import Settings

DOCUMENTS = Path("documents")  # 청크의 원본 문서 — 메타데이터의 source가 파일 이름이다
# 원래 컬렉션은 문서를 Markdown 제목(#, ##, ###)에서 잘라 만들었다. 제목 줄은 청크의 글에서 빠지고 메타데이터의 이 칸들에 들어 있다
HEADING_KEYS = ("doc_title", "title", "chapter", "section")

# Anthropic의 Contextual Retrieval 글에 실린 프롬프트를 옮기고, 한국어로 쓰라는 것과 장 · 조의 제목을 넣으라는 것만 더했다.
# 문서가 앞, 청크가 뒤다. 문서가 길면 같은 문서의 청크끼리 요청의 앞부분이 같아서 prompt-caching의 프롬프트 캐시가 걸린다.
# 우리 문서는 1,100~1,300토큰이라 걸리지 않았다(11-13에 차례로 보내 봐도 캐시에서 읽은 토큰 0).
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "user",
            """<document>
{document}
</document>

Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>

Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk.
Write it in Korean, in one or two sentences, and name the document and the chapter and article headings the chunk belongs to.
Answer only with the succinct context and nothing else.""",
        )
    ]
)


def main(args: argparse.Namespace) -> int:
    settings = Settings()
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    if args.target == settings.chroma_collection:  # 청크를 읽어 올 컬렉션(= 지금 설정이 가리키는, 서비스가 쓰는 컬렉션)을 지우게 된다
        print(f"{args.target}은(는) 지금 서비스가 쓰는 컬렉션입니다. 다른 이름으로 만들고, 재 본 뒤에 옮겨 타세요.")
        return 2
    if args.target in [collection.name for collection in client.list_collections()]:
        if not args.replace:  # 이미 있는 컬렉션(특히 서비스가 쓰는 것)을 조용히 덮어쓰지 않는다
            print(f"컬렉션 {args.target}이(가) 이미 있습니다. 지우고 다시 만들려면 --replace를 붙이세요.")
            return 2
        client.delete_collection(args.target)
        # 서비스는 기동할 때 컬렉션의 id를 받아 두고 쓴다. 같은 이름으로 다시 만들어도 id가 달라져서, 그 컬렉션을 보던 서비스는 모든 요청이 500이 된다
        print(f"⚠️ {args.target}을(를) 지우고 다시 만듭니다. 이 컬렉션을 보고 있는 서비스가 있으면 다시 띄워야 합니다 (docker compose restart app).")

    stored = client.get_collection(settings.chroma_collection).get(include=["documents", "metadatas"])
    # 읽어 온 컬렉션이 이미 맥락을 붙인 것일 수 있다(서비스를 옮긴 뒤에 다시 돌릴 때) → 붙인 글을 떼고 원래 글에서 다시 시작한다
    chunks = [chunk[meta.get("context_chars", 0) :] for chunk, meta in zip(stored["documents"], stored["metadatas"], strict=True)]
    metadatas = [{key: value for key, value in meta.items() if key != "context_chars"} for meta in stored["metadatas"]]
    print(f"{settings.chroma_collection}의 청크 {len(chunks)}개를 읽었습니다.")

    contexts = None
    if args.headings:
        # 제목은 이미 메타데이터에 있다 → LLM을 부르지 않고 "문서 > 장 > 조" 한 줄로 붙인다. 돈이 들지 않고, 만들 때마다 같다
        contexts = [" > ".join(meta[key] for key in HEADING_KEYS if meta.get(key)) for meta in metadatas]
        print(f"제목 {len(contexts)}개를 붙입니다 (LLM 호출 없음)")
    elif not args.no_context:
        documents = {meta["source"]: (DOCUMENTS / f"{meta['source']}.md").read_text(encoding="utf-8") for meta in metadatas}
        replies = (PROMPT | ChatOpenAI(model=settings.small_llm_model)).batch(
            [{"document": documents[meta["source"]], "chunk": chunk} for chunk, meta in zip(chunks, metadatas, strict=True)],
            config={"max_concurrency": 4},
        )
        contexts = [reply.text.strip() for reply in replies]
        tokens_in = sum(reply.usage_metadata["input_tokens"] for reply in replies)
        tokens_out = sum(reply.usage_metadata["output_tokens"] for reply in replies)
        print(f"맥락 {len(contexts)}개를 썼습니다 ({settings.small_llm_model} · 입력 {tokens_in:,}토큰 · 출력 {tokens_out:,}토큰)")

    if contexts:
        shortest = min(range(len(chunks)), key=lambda i: len(chunks[i]))
        print(f"\n가장 짧은 청크({len(chunks[shortest])}자)에 붙인 글:\n{contexts[shortest]}\n\n{chunks[shortest]}\n")
        # 붙인 글과 청크를 합쳐서 임베딩하고 저장한다. 붙인 글이 몇 글자인지만 메타데이터에 적어 둔다 — 원래 글이 어디서 시작하는지 나중에 알 수 있게.
        # 붙인 글을 통째로 메타데이터에 넣지 않는다: 도구가 돌려주는 Document에는 메타데이터도 실려서, 모델이 같은 글을 두 번 읽게 된다
        prefixes = [f"{context}\n\n" for context in contexts]
        chunks = [prefix + chunk for prefix, chunk in zip(prefixes, chunks, strict=True)]
        metadatas = [meta | {"context_chars": len(prefix)} for prefix, meta in zip(prefixes, metadatas, strict=True)]

    target = Chroma(collection_name=args.target, embedding_function=OpenAIEmbeddings(model=settings.embedding_model), client=client)
    target.add_texts(chunks, metadatas=metadatas)
    print(f"컬렉션 {args.target}에 청크 {target._collection.count()}개를 색인했습니다.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="새로 만들 컬렉션 이름 (예: inhouse-contextual)")
    parser.add_argument("--no-context", action="store_true", help="아무것도 붙이지 않고 같은 청크를 그대로 색인한다 (대조군)")
    parser.add_argument("--headings", action="store_true", help="LLM을 부르지 않고, 메타데이터에 있는 제목(문서 · 장 · 조)만 붙인다")
    parser.add_argument("--replace", action="store_true", help="같은 이름의 컬렉션이 있으면 지우고 다시 만든다")
    raise SystemExit(main(parser.parse_args()))
