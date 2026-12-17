"""시맨틱 캐시의 문턱을 고른다 (redis-cache).

저장소 루트에서:
    uv run python scripts/cache_sweep.py
    uv run python scripts/cache_sweep.py --judge                        # 임베딩만일 때와, 작은 모델의 판정을 붙였을 때를 나란히
    uv run python scripts/cache_sweep.py --judge --model gpt-5.4-nano   # 판정 모델을 바꿔서

`datasets/paraphrases.csv`의 줄마다 질문이 셋이다: 캐시에 들어 있을 질문(base_question), 같은 뜻을 다르게 쓴
질문(paraphrase), 비슷해 보이지만 답이 다른 질문(near_miss). 캐시가 쓰는 것과 같은 임베딩 모델로 거리를 재서,
문턱마다 '같은 뜻을 맞힌 수'와 '다른 질문에 옛 답을 내준 수'를 센다. 서버도 Redis도 필요 없다 — 거리만 잰다.

--judge(redis-cache)는 서비스의 판정(`server/app/cache_judge.py`)을 그대로 불러서, 쌍마다 캐시의 답을 내줘도 되는지 세 번씩 묻는다.
캐시에 든 답으로는 골든 정답을 쓴다. 판정은 실행마다 조금씩 달라서 세 번을 다 본다.
"""

import argparse
import asyncio
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.cache_judge import build_judge
from app.config import Settings

PAIRS = Path("datasets/paraphrases.csv")
GOLDEN = Path("datasets/sampled_golden_dataset.csv")
THRESHOLDS = [0.05, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40]  # 0.10이 redisvl SemanticCache의 기본값이다
RUNS = 3  # 판정은 쌍마다 이만큼 묻는다


async def ask_judge(rows: list[dict], model: str) -> tuple[np.ndarray, np.ndarray, float]:
    """쌍마다 '이 답을 내줘도 되나'를 RUNS번 묻는다. 된다고 한 횟수(같은 뜻 · 다른 질문)와 판정 한 번의 시간을 돌려준다."""
    with GOLDEN.open(encoding="utf-8") as f:
        answers = {row["question"]: row["answer"] for row in csv.DictReader(f)}
    judge = build_judge(Settings().model_copy(update={"cache_judge_model": model}))
    slots = asyncio.Semaphore(8)  # 한꺼번에 84개를 보내지 않는다
    seconds = []

    async def one(question: str, row: dict) -> bool:
        async with slots:
            start = time.perf_counter()
            agreed = await judge(question, {"prompt": row["base_question"], "response": answers[row["base_question"]]})
            seconds.append(time.perf_counter() - start)
            return agreed

    results = await asyncio.gather(*(one(row[column], row) for row in rows for column in ("paraphrase", "near_miss") for _ in range(RUNS)))
    same, other = np.array(results).reshape(len(rows), 2, RUNS).sum(axis=2).T
    return same, other, statistics.median(seconds)


def main(args: argparse.Namespace) -> None:
    with PAIRS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    columns = ["base_question", "paraphrase", "near_miss"]
    vectors = OpenAIEmbeddings(model="text-embedding-3-large").embed_documents([row[c] for row in rows for c in columns])
    base, same, other = np.array(vectors).reshape(len(rows), 3, -1).transpose(1, 0, 2)

    # Redis의 COSINE 거리와 같은 정의: 1 - 코사인 유사도 (0이면 같은 문장, 클수록 멀다). OpenAI 임베딩은 길이가 1이라 내적이 곧 유사도다
    same_distance = 1 - (base * same).sum(axis=1)
    other_distance = 1 - (base * other).sum(axis=1)

    if args.judge:
        same_yes, other_yes, seconds = asyncio.run(ask_judge(rows, args.model))
        print(f"판정 모델 {args.model} · 쌍마다 {RUNS}번 · 판정 한 번 {seconds:.1f}초(가운데 값)")
        print(f"같은 뜻 {len(rows)}쌍에 '내줘도 된다' {same_yes.sum()}/{RUNS * len(rows)}번 · 다른 질문 {len(rows)}쌍에 '내줘도 된다' {other_yes.sum()}/{RUNS * len(rows)}번\n")
        print("        임베딩만                           임베딩 + 판정")
        print("문턱    같은 뜻을 맞힘   다른 질문에 옛 답     같은 뜻을 맞힘   다른 질문에 옛 답")
        for threshold in THRESHOLDS:
            near, far = same_distance <= threshold, other_distance <= threshold
            # 같은 뜻은 세 번 다 된다고 해야 맞힌 것으로, 다른 질문은 한 번이라도 된다고 하면 옛 답을 내준 것으로 센다
            print(f"{threshold:.2f}    {near.sum():2d}/{len(rows)}          {far.sum():2d}/{len(rows)}               {(near & (same_yes == RUNS)).sum():2d}/{len(rows)}          {(far & (other_yes > 0)).sum():2d}/{len(rows)}")
        print(f"\n판정이 세 번 다 된다고 하지 않은 '같은 뜻' ({(same_yes < RUNS).sum()}쌍)")
        for i in np.flatnonzero(same_yes < RUNS):
            print(f"  {same_yes[i]}/{RUNS}  {same_distance[i]:.3f}  {rows[i]['base_question']}  ↔  {rows[i]['paraphrase']}")
        print(f"판정이 한 번이라도 된다고 한 '다른 질문' ({(other_yes > 0).sum()}쌍)")
        for i in np.flatnonzero(other_yes > 0):
            print(f"  {other_yes[i]}/{RUNS}  {other_distance[i]:.3f}  {rows[i]['base_question']}  ↔  {rows[i]['near_miss']}")
        return

    print("문턱    같은 뜻을 맞힘   다른 질문에 옛 답")
    for threshold in THRESHOLDS:
        print(f"{threshold:.2f}    {(same_distance <= threshold).sum():2d}/{len(rows)}          {(other_distance <= threshold).sum():2d}/{len(rows)}")

    print("\n가장 가까운 '다른 질문' 셋")
    for i in np.argsort(other_distance)[:3]:
        print(f"  {other_distance[i]:.3f}  {rows[i]['base_question']}  ↔  {rows[i]['near_miss']}")
    print("가장 먼 '같은 뜻' 셋")
    for i in np.argsort(same_distance)[-3:][::-1]:
        print(f"  {same_distance[i]:.3f}  {rows[i]['base_question']}  ↔  {rows[i]['paraphrase']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="작은 모델의 판정을 붙였을 때를 같이 잰다")
    parser.add_argument("--model", default=Settings().cache_judge_model, help="판정 모델 (기본은 서비스가 쓰는 모델)")
    main(parser.parse_args())
