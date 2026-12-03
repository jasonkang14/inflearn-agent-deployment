"""검색기만 잰다 (hybrid-search) — 에이전트도 LLM도 거치지 않고, 질문을 검색기에 바로 넣는다.

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/retrieval_eval.py            # dense · BM25 · 하이브리드
    uv run python scripts/retrieval_eval.py --rerank   # 재순위까지 (처음 한 번 모델을 내려받는다)
    uv run python scripts/retrieval_eval.py --show "법인카드 사용 후 정산 기한은 언제까지인가요?"   # 문항 하나의 검색 결과

재는 것: 검색해 온 상위 k개 청크 안에 '근거'가 있나. 근거는 `datasets/retrieval_evidence.csv`에 문항마다 적어 둔
짧은 문자열이다(정산 기한 문항이면 "3영업일"). 청크 id가 아니라 글자로 확인하니까 색인을 다시 만들어도 쓸 수 있다.

- 찾음: 근거가 든 청크가 상위 k개 안에 있는 문항 수.
- MRR: 그 청크가 몇 번째였나의 역수(1번째 1, 2번째 0.5, 못 찾으면 0)를 평균한 값. 1에 가까울수록 위에서 찾았다.

스코어보드의 recall과는 다른 숫자다. 스코어보드는 서비스 전체를 지나간 뒤 '맞는 문서를 골랐나'를 보고,
여기는 검색기 하나만 떼어서 '맞는 청크를 가져왔나'를 본다.
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 검색 호출이 서비스 트레이스 사이에 섞이지 않게 (스코어보드와 같은 이유)
os.environ.setdefault("CHROMA_HOST", "localhost")  # compose가 이 컴퓨터에만 열어 둔 Chroma 서버 — 앱과 같은 DB를 본다
os.environ.setdefault("CHROMA_PORT", "8001")

# 다른 스크립트는 API 경계에서 부르지만, 여기는 서비스가 쓰는 검색기를 그대로 가져와야 같은 것을 잰다
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.config import Settings
from app.retrieval import build_hybrid_retriever, build_vector_store, two_char_tokens
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

GOLDEN = Path("datasets/sampled_golden_dataset.csv")
EVIDENCE = Path("datasets/retrieval_evidence.csv")
PARAPHRASES = Path("datasets/paraphrases.csv")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def body(chunk: Document) -> str:
    """청크의 원래 글. contextual-retrieval의 색인은 청크 앞에 맥락 문장을 붙인다 — 근거는 붙인 문장이 아니라 원래 글에서 찾아야 한다."""
    return chunk.page_content[chunk.metadata.get("context_chars", 0) :]


def score(search, questions: list[str], evidence: list[str]) -> tuple[int, float]:
    """문항마다 검색해서, 근거가 든 청크의 순위(1부터)를 본다."""
    ranks = []
    for question, proof in zip(questions, evidence, strict=True):
        found = [i for i, chunk in enumerate(search(question), 1) if proof in body(chunk)]
        ranks.append(found[0] if found else None)
    return sum(rank is not None for rank in ranks), sum(1 / rank for rank in ranks if rank) / len(ranks)


def main(args: argparse.Namespace) -> None:
    k = args.k
    golden = read(GOLDEN)
    evidence = {row["question"]: row["evidence"] for row in read(EVIDENCE)}
    reworded = {row["base_question"]: row["paraphrase"] for row in read(PARAPHRASES)}
    proofs = [evidence[ex["question"]] for ex in golden]
    question_sets = {"골든": [ex["question"] for ex in golden], "바꿔 쓴": [reworded[ex["question"]] for ex in golden]}

    store = build_vector_store(Settings())
    stored = store.get(include=["documents", "metadatas"])
    chunks = [Document(page_content=text, metadata=meta) for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)]
    hybrid = build_hybrid_retriever(store, k=k)  # 서비스가 HYBRID_SEARCH=true일 때 쓰는 검색기 그대로

    def in_document(question: str) -> list[Document]:
        # 지금 서비스의 방식: 문서를 먼저 고르고 그 안에서 찾는다. 여기서는 문서를 맞게 골랐다고 치고 검색기만 본다
        sources = next(ex["source"] for ex in golden if question in (ex["question"], reworded[ex["question"]])).split("/")
        return [chunk for source in sources for chunk in store.similarity_search(question, k=k, filter={"source": source})][:k]

    searches = {
        "문서 안에서 dense (지금 서비스)": in_document,
        "전체에서 dense": lambda q: store.similarity_search(q, k=k),
        "전체에서 BM25 (공백으로 자름)": BM25Retriever.from_documents(chunks, k=k).invoke,
        "전체에서 BM25 (두 글자씩)": BM25Retriever.from_documents(chunks, k=k, preprocess_func=two_char_tokens).invoke,
        # EnsembleRetriever는 두 검색기의 결과를 합쳐서 돌려준다(최대 2k개) → 같은 개수로 비교하려면 k개로 자른다
        "전체에서 하이브리드": lambda q: hybrid.invoke(q)[:k],
        f"전체에서 dense, {2 * k}개": lambda q: store.similarity_search(q, k=2 * k),
        "전체에서 하이브리드, 안 자름": hybrid.invoke,  # 최대 2k개
    }

    if args.show:  # 문항 하나를 골라, 세 가지 방식이 가져온 청크를 순서대로 본다. ✔ = 근거가 든 청크
        if args.show not in evidence:
            raise SystemExit("골든 문항 중 하나를 그대로 적어 주세요 (datasets/retrieval_evidence.csv의 question)")
        print(f"근거: {evidence[args.show]}")
        for name in ("문서 안에서 dense (지금 서비스)", "전체에서 dense", "전체에서 하이브리드"):
            print(f"\n{name}")
            for rank, chunk in enumerate(searches[name](args.show), 1):
                mark = "✔" if evidence[args.show] in body(chunk) else " "
                print(f"  {rank} {mark} {chunk.metadata['source']:<36}{len(chunk.page_content):>5,}자  {chunk.page_content.strip().splitlines()[0][:40]}")
        return

    if args.rerank:
        # FlashRank: CPU에서 도는 작은 재순위 모델. 질문과 청크를 한 쌍씩 같이 읽고 점수를 매긴다 (dev 의존성 — 서비스 이미지에는 없다)
        from flashrank import Ranker, RerankRequest
        from tokenizers import Tokenizer

        # log_level의 기본값 INFO는 루트 로거까지 INFO로 올린다 → 검색할 때마다 HTTP 요청 로그가 찍힌다
        ranker = Ranker(model_name=args.rerank_model, log_level="WARNING")
        # 이 모델은 질문과 청크를 합쳐 512토큰까지만 읽는다. 청크가 그보다 길면 뒤쪽은 보지 못한다
        untruncated = Tokenizer.from_str(ranker.tokenizer.to_str())
        untruncated.no_truncation()
        lengths = [len(untruncated.encode(chunk.page_content).ids) for chunk in chunks]
        longest = max(range(len(chunks)), key=lengths.__getitem__)
        print(f"재순위 모델이 한 번에 읽는 길이 512토큰 · 그보다 긴 청크 {sum(n > 512 for n in lengths)}/{len(chunks)}개")
        print(f"가장 긴 청크 {len(chunks[longest].page_content):,}자 = {lengths[longest]:,}토큰\n")

        def reranked(question: str) -> list[Document]:
            candidates = hybrid.invoke(question)  # 하이브리드가 가져온 최대 2k개를 다시 줄 세워 k개만 남긴다
            passages = [{"id": i, "text": chunk.page_content} for i, chunk in enumerate(candidates)]
            return [candidates[hit["id"]] for hit in ranker.rerank(RerankRequest(query=question, passages=passages))][:k]

        searches[f"하이브리드 {2 * k}개 → 재순위 → {k}개"] = reranked

    per_document = Counter(chunk.metadata["source"] for chunk in chunks)  # 문서마다 청크가 몇 개인가 — '문서 안에서' 줄을 읽을 때 필요하다
    print(f"컬렉션 {store._collection.name} · 문서 {len(per_document)}개 · 청크 {len(chunks)}개(문서마다 {min(per_document.values())}~{max(per_document.values())}개)")
    print(f"상위 {k}개 안에 근거가 있나\n")
    print(f"{'':<34}{'골든 14문항':<16}{'바꿔 쓴 14문항':<16}걸린 시간")
    print(f"{'':<34}{'찾음   MRR':<17}{'찾음   MRR':<17}(28번 검색)")
    for name, search in searches.items():
        started = time.perf_counter()
        cells = [score(search, questions, proofs) for questions in question_sets.values()]
        elapsed = time.perf_counter() - started
        pad = " " * max(0, 34 - sum(2 if "가" <= ch <= "힣" else 1 for ch in name))  # 한글은 터미널에서 두 칸이다
        print(name + pad + "".join(f"{found:2d}/14  {mrr:.3f}    " for found, mrr in cells) + f"{elapsed:5.1f}초")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4, help="검색해 올 청크 수 (서비스의 기본값은 4)")
    parser.add_argument("--show", metavar="문항", help="표 대신, 골든 문항 하나의 검색 결과를 순서대로 보여 준다")
    parser.add_argument("--rerank", action="store_true", help="하이브리드 결과를 FlashRank로 다시 줄 세운 줄을 더한다")
    parser.add_argument("--rerank-model", default="ms-marco-MultiBERT-L-12", help="FlashRank 모델 (기본은 여러 언어용)")
    main(parser.parse_args())
