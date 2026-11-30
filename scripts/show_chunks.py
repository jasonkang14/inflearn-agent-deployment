"""같은 청크가 컬렉션마다 어떻게 다른지 본다 (contextual-retrieval) — 앞에 붙인 글, 그 글 때문에 임베딩이 움직인 거리, 질문 하나에서의 순위.

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/show_chunks.py               # 청크마다 한 줄: 컬렉션마다 붙인 글자 수 · 임베딩이 움직인 거리
    uv run python scripts/show_chunks.py --chunk 7     # 청크 하나를 컬렉션마다 통째로 (번호는 위 표의 번호)
    uv run python scripts/show_chunks.py --question "법인카드 사용 후 정산 기한은 언제까지인가요?"   # 질문 하나에 청크마다 순위 · 거리
    uv run python scripts/show_chunks.py inhouse-collection inhouse-headings   # 컬렉션을 골라서 (첫 번째가 기준)

- 컬렉션을 고르지 않으면 Chroma 서버의 컬렉션을 전부 본다. 서비스의 컬렉션(CHROMA_COLLECTION)이 기준이고, 나머지는 붙인 글이 짧은 것부터.
- 청크 번호는 기준 컬렉션에서 읽은 순서다. 컬렉션끼리는 원래 글(붙인 글을 뗀 것)로 짝을 맞춘다 — contextual_reindex.py가 id를 새로 만든다.
- 붙인 글자 수는 contextual_reindex.py가 적어 둔 context_chars다(빈 줄 포함) — 원래 글자 수 + 붙인 글자 수 = 저장된 글자 수.
- 거리는 Chroma의 l2(제곱 거리)라 작을수록 가깝다. 대조군이 0에 가까우면, 다른 컬렉션의 거리는 붙인 글 때문이다.
- --question은 문서 전체에서 벡터 검색만 한다. 하이브리드 검색에서 임베딩이 바꾸는 쪽이다.
"""

import argparse
import os
import sys
from pathlib import Path
from textwrap import indent

import chromadb
import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 질문 임베딩 호출이 서비스 트레이스 사이에 섞이지 않게 (스코어보드와 같은 이유)
os.environ.setdefault("CHROMA_HOST", "localhost")  # compose가 이 컴퓨터에만 열어 둔 Chroma 서버 — 앱이 보는 것과 같은 DB
os.environ.setdefault("CHROMA_PORT", "8001")

# 기준 컬렉션 · 임베딩 모델 · 모델에 가는 청크 수는 서비스의 설정에서 읽는다 — 서비스가 보는 것과 같은 것을 보게
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.config import Settings
from app.retrieval import TOP_K

# 같은 폴더의 스크립트에서 가져온다 — 제목 칸은 색인할 때 붙인 것과 같게, 표는 한글 폭을 맞춘 것 그대로
from contextual_reindex import HEADING_KEYS
from show_retrieval import table


def load(client: chromadb.ClientAPI, name: str) -> dict[str, dict]:
    """컬렉션 하나를 원래 글을 열쇠로 읽는다. 순서는 Chroma가 돌려준 그대로다 (= 청크 번호)."""
    stored = client.get_collection(name).get(include=["documents", "metadatas", "embeddings"])
    chunks = {}
    for text, meta, vector in zip(stored["documents"], stored["metadatas"], stored["embeddings"], strict=True):
        cut = meta.get("context_chars", 0)  # contextual_reindex.py가 적어 둔, 붙인 글의 길이
        chunks[text[cut:]] = {"added": cut, "prefix": text[:cut].strip(), "meta": meta, "vector": np.asarray(vector)}
    return chunks


def heading(meta: dict) -> str:
    return next((meta[key] for key in reversed(HEADING_KEYS) if meta.get(key)), "-")  # 가장 안쪽 제목 (조 → 장 → 문서)


def moved(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a - b) ** 2).sum())  # Chroma의 l2와 같은 제곱 거리


def flat(text: str) -> str:
    return " ".join(text.split())  # 표 한 줄에 들어가게 줄바꿈을 없앤다


def overview(names: list[str], loaded: dict, bodies: list[str]) -> None:
    base = loaded[names[0]]
    print(f"기준: {names[0]} · 칸마다 '+붙인 글자 수 · 기준에서 임베딩이 움직인 거리'\n")
    rows = []
    for number, body in enumerate(bodies, 1):
        meta = base[body]["meta"]
        cells = [f"+{loaded[n][body]['added']} · {moved(base[body]['vector'], loaded[n][body]['vector']):.3f}" for n in names[1:]]
        rows.append([str(number), meta["source"], heading(meta), str(len(body)), *cells, flat(body)[:20]])
    table(["번호", "문서", "조항", "글자", *names[1:], "청크"], rows)


def detail(number: int, names: list[str], loaded: dict, bodies: list[str]) -> None:
    body = bodies[number - 1]
    base = loaded[names[0]][body]
    print(f"\n── 청크 {number} · {base['meta']['source']} · {heading(base['meta'])} · 원래 글 {len(body)}자")
    for name in names:
        chunk = loaded[name][body]
        shift = "기준" if name == names[0] else f"거리 {moved(base['vector'], chunk['vector']):.3f}"
        print(f"\n   [{name}] {len(body)}자 " + (f"→ {len(body) + chunk['added']}자" if chunk["added"] else "그대로") + f" · {shift}")
        if chunk["prefix"]:
            print(indent(chunk["prefix"], " " * 6))
    print(f"\n   원래 글 (모든 컬렉션에 같다):\n{indent(body.strip(), ' ' * 6)}")


def by_question(question: str, settings: Settings, client: chromadb.ClientAPI, names: list[str], loaded: dict, bodies: list[str]) -> None:
    vector = OpenAIEmbeddings(model=settings.embedding_model).embed_query(question)  # 청크를 임베딩한 모델과 같은 모델 — 한 번만 부른다
    found = {}
    for name in names:
        # 청크를 전부 가져와서 순위를 매긴다 — 4등 밖으로 밀려난 청크가 몇 등인지도 보이게
        hits = client.get_collection(name).query(query_embeddings=[vector], n_results=len(bodies), include=["documents", "metadatas", "distances"])
        found[name] = {
            text[meta.get("context_chars", 0) :]: (rank, distance)
            for rank, (text, meta, distance) in enumerate(zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0], strict=True), 1)
        }
    shown = sorted((b for b in bodies if any(found[n][b][0] <= TOP_K for n in names)), key=lambda b: found[names[0]][b][0])
    print(f"\n── 질문: {question}")
    print(f"   벡터 검색만 · 문서 전체 · 칸마다 '순위 · 거리' · 어느 컬렉션에서든 {TOP_K}등 안에 든 청크만\n")
    rows = []
    for body in shown:
        meta = loaded[names[0]][body]["meta"]
        cells = [f"{found[n][body][0]} · {found[n][body][1]:.3f}" for n in names]
        rows.append([str(bodies.index(body) + 1), meta["source"], heading(meta), *cells, flat(body)[:20]])
    table(["번호", "문서", "조항", *names, "청크"], rows)


def main(args: argparse.Namespace) -> int:
    settings = Settings()
    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    on_server = [collection.name for collection in client.list_collections()]
    unknown = [name for name in args.collections if name not in on_server]
    if unknown:
        print(f"Chroma 서버에 없는 컬렉션: {', '.join(unknown)} (있는 것: {', '.join(on_server)})")
        return 2

    names = args.collections or on_server
    loaded = {name: load(client, name) for name in names}
    if not args.collections:
        # 서비스의 컬렉션이 기준이고, 나머지는 붙인 글이 짧은 것부터 — 아무것도 안 붙인 대조군 → 제목 → LLM이 쓴 맥락
        others = sorted((n for n in names if n != settings.chroma_collection), key=lambda n: np.mean([c["added"] for c in loaded[n].values()]))
        names = [settings.chroma_collection, *others] if settings.chroma_collection in loaded else others
    skipped = [name for name in names[1:] if loaded[name].keys() != loaded[names[0]].keys()]  # 다른 청크로 만든 컬렉션은 짝을 맞출 수 없다
    for name in skipped:
        print(f"{name}은(는) {names[0]}와 청크가 달라서 뺍니다.")
    names = [name for name in names if name not in skipped]
    bodies = list(loaded[names[0]])

    for number in args.chunk or []:
        if not 1 <= number <= len(bodies):
            print(f"청크 번호는 1부터 {len(bodies)}까지입니다.")
            return 2
        detail(number, names, loaded, bodies)
    if args.question:
        by_question(args.question, settings, client, names, loaded, bodies)
    if not args.chunk and not args.question:
        overview(names, loaded, bodies)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("collections", nargs="*", help="볼 컬렉션 이름 — 첫 번째가 기준 (빼면 서버의 컬렉션 전부)")
    parser.add_argument("--chunk", type=int, nargs="+", help="이 번호의 청크를 컬렉션마다 통째로 본다")
    parser.add_argument("--question", help="이 질문으로 컬렉션마다 벡터 검색해서 청크의 순위와 거리를 본다")
    raise SystemExit(main(parser.parse_args()))
