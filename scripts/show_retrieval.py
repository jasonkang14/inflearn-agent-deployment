"""검색 로그(RETRIEVAL_LOG=true)를 표로 본다 (hybrid-search) — 청크를 왜 골랐는지 숫자로.

저장소 루트에서, 질문을 보낸 뒤:
    docker compose logs app --no-log-prefix --since 2m | uv run python scripts/show_retrieval.py

- 하이브리드 끔: FAQ 확인(LLM 판정) → LLM이 고른 문서 → 그 문서 안에서 가져온 청크. 거리는 작을수록 가깝다.
- 하이브리드 켬: 후보 청크마다 최종 순위 · RRF 점수 · BM25 순위와 점수 · dense 순위와 거리. 위의 4개만 모델에 간다.
- 리랭커 켬(RERANK=llm|cross-encoder, contextual-retrieval): 리랭커 점수와 RRF 순위가 앞에 붙는다. 최종 순위는 리랭커 점수 순서다.
- 서버 로그는 JSON 한 줄씩이다(tracing-baseline). 여기서는 message가 "retrieval"인 줄만 읽는다.
"""

import json
import sys
import unicodedata


def width(text: str) -> int:
    """터미널에서 차지하는 칸 수. 한글은 두 칸이다 (show_scoreboard.py와 같다)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def table(header: list[str], rows: list[list[str]], cut: int | None = None) -> None:
    sizes = [max(width(r[c]) for r in [header, *rows]) for c in range(len(header) - 1)]  # 마지막 칸(청크)은 맞추지 않는다
    for i, cells in enumerate([header, *rows]):
        if cut is not None and i == cut + 1:
            print("   " + "· " * 20 + "여기까지 모델에 간다")
        print("   " + "  ".join([cell + " " * (sizes[c] - width(cell)) for c, cell in enumerate(cells[:-1])] + [cells[-1]]))


def show(record: dict) -> None:
    mode, step = record["mode"], record["step"]
    reranked = mode == "hybrid" and bool(record["chunks"]) and "rerank" in record["chunks"][0]  # 점수를 못 받은 요청은 RRF 표 그대로
    print(f"\n── 하이브리드 {'끔' if mode == 'off' else '켬'}{' · 리랭커 ' + record['rerank'] if reranked else ''} · {step} · {record['question'][:50]}")  # 켬은 에이전트가 고쳐 쓴 검색어다
    if step == "check_faq":
        print(f"   LLM 판정: {record['verdict']} → " + ("FAQ만 읽고 답한다" if record["verdict"] == "Yes" else "다른 문서를 고른다"))
    if step == "get_document_name":
        print(f"   LLM이 고른 문서: {record['document']}")
        return
    chunks = record["chunks"]
    if mode == "off":
        table(["순위", "거리", "문서", "청크"], [[str(c["rank"]), f"{c['distance']:.3f}", c["source"], c["text"][:28]] for c in chunks])
        return
    rows = [
        [str(c["rank"]), f"{c['rrf']:.5f}", str(c["bm25_rank"] or "-"), f"{c['bm25']:.2f}",
         str(c["dense_rank"] or "-"), f"{c['distance']:.3f}" if c["distance"] is not None else "-", c["source"], c["text"][:28]]  # 한 줄에 들어가게
        for c in chunks
    ]
    header = ["최종", "RRF", "BM25 순위", "BM25 점수", "dense 순위", "거리", "문서", "청크"]
    if reranked:  # 리랭커 점수 · RRF 순위를 최종 순위 바로 뒤에
        header[1:1] = ["리랭커", "RRF 순위"]
        rows = [[r[0], f"{c['rerank']:g}", str(c["rrf_rank"]), *r[1:]] for r, c in zip(rows, chunks, strict=True)]
    kept = sum(c["kept"] for c in chunks)
    table(header, rows, cut=kept if kept < len(rows) else None)


def main() -> None:
    for line in sys.stdin:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # uvicorn 기동 메시지 같은 JSON이 아닌 줄
        if isinstance(record, dict) and record.get("message") == "retrieval":
            show(record)


if __name__ == "__main__":
    main()
