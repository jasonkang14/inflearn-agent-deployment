"""9.1 — 검색기 수준 recall 비교: dense vs BM25 vs 하이브리드 (vs +재순위).

에이전트를 거치지 않고 **검색기만** 잰다 (임베딩 API만 호출, LLM 없음 → 빠르고 거의 무료).
전체 코퍼스에서 질문으로 바로 검색했을 때, 정답 문서의 청크가 상위 k에 드는가.

주의: 이 값은 스코어보드의 retrieval_recall(에이전트가 실제로 회수한 문서 기준)과 측정 방식이 다르다 —
여기는 검색 기법 자체의 품질을 분리해서 보는 실험이다. 병목이 어디인지 알려면 둘을 따로 재야 한다.

    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/retrieval_eval.py [--k 4] [--collection inhouse-collection]
    ... --rerank            # FlashRank 재순위 2종도 함께 (모델 다운로드: TinyBERT 3.4MB · MultiBERT-L-12 103MB, 압축 기준)
"""

import argparse
import sys
import warnings

import pandas as pd
from dotenv import load_dotenv

from app.config import ROOT, get_settings

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from app.retrieval import build_vector_store, load_chunks  # noqa: E402

GOLDEN = ROOT / "datasets" / "sampled_golden_dataset.csv"


def recall_at_k(retrieve, df: pd.DataFrame, k: int, name: str) -> float:
    hits, misses = 0, []
    for _, r in df.iterrows():
        got = {d.metadata.get("source") for d in retrieve(r["question"], k)}
        gold = set(str(r["source"]).split("/"))  # 'a/b'(다문서 정답)는 둘 중 하나면 정답
        if gold & got:
            hits += 1
        else:
            misses.append((r["question"][:30], str(r["source"]), sorted(x for x in got if x)))
    rec = hits / len(df)
    print(f"{name:<28} recall@{k} = {rec:.3f}  ({hits}/{len(df)})")
    for q, gold, got in misses:
        print(f"    ✗ {q:<32} gold={gold:<40} got={got}")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--rerank", action="store_true", help="FlashRank 재순위도 함께 측정 (모델 다운로드)")
    ap.add_argument("--rerank-models", nargs="*", default=["ms-marco-TinyBERT-L-2-v2", "ms-marco-MultiBERT-L-12"],
                    help="비교할 재순위 모델 (MultiBERT = 다국어)")
    args = ap.parse_args()

    settings = get_settings()
    if args.collection:
        settings = settings.model_copy(update={"chroma_collection": args.collection})
    df = pd.read_csv(GOLDEN)
    store = build_vector_store(settings)
    print(f"컬렉션 {settings.chroma_collection} (청크 {store._collection.count()}개) · 골든 {len(df)}문항 · k={args.k}\n")

    results = {"dense": recall_at_k(lambda q, k: store.similarity_search(q, k=k), df, args.k, "dense (현재 기본)")}

    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.retrievers import BM25Retriever

    bm25 = BM25Retriever.from_documents(load_chunks())
    bm25.k = args.k
    results["bm25"] = recall_at_k(lambda q, k: bm25.invoke(q), df, args.k, "BM25 (키워드)")
    ens = EnsembleRetriever(retrievers=[bm25, store.as_retriever(search_kwargs={"k": args.k})], weights=[0.4, 0.6])
    results["hybrid"] = recall_at_k(lambda q, k: ens.invoke(q), df, args.k, "hybrid (BM25 0.4 + dense 0.6)")

    if args.rerank:
        from langchain_classic.retrievers import ContextualCompressionRetriever
        from langchain_community.document_compressors import FlashrankRerank

        import logging

        for name in ("httpx", "httpx2"):  # flashrank가 루트 로거를 INFO로 올려 HTTP 로그가 쏟아진다
            logging.getLogger(name).setLevel(logging.WARNING)

        for model in args.rerank_models:
            try:  # 재순위 모델은 프로세스당 1개만 — 요청마다 만들면 메모리가 터진다(OOM 137)
                cc = ContextualCompressionRetriever(base_compressor=FlashrankRerank(model=model, top_n=args.k), base_retriever=ens)
                results[f"hybrid+rerank({model})"] = recall_at_k(lambda q, k: cc.invoke(q), df, args.k, f"hybrid + {model}")
            except Exception as exc:
                print(f"{model}: 사용 불가 — {type(exc).__name__}: {str(exc)[:100]}")

    print("\n요약:", {k: round(v, 3) for k, v in results.items()})
    best = max(results, key=results.get)
    print(f"최고: {best} ({results[best]:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
