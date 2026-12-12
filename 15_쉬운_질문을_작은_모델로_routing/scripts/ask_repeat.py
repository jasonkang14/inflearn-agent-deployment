"""한 문항을 여러 번 물어서 몇 번 맞는지 센다 (contextual-retrieval).

저장소 루트에서, 스택을 띄워 둔 채로 (시맨틱 캐시는 끄고 — 이 질문의 답이 캐시에 들어 있으면 물을 때마다 그 답이 나온다):
    uv run python scripts/ask_repeat.py "법인카드 사용 후 정산 기한은 언제까지인가요?"

스코어보드는 문항마다 한 번만 묻는다. 물을 때마다 답이 달라지는 문항은 한 번으로는 맞는지 틀리는지 알 수 없다.
스코어보드에서 한 문항이 달라졌으면 그 문항만 여러 번 물어서 가린다.
"""

import argparse
import asyncio
import csv

import httpx

# 같은 폴더의 스코어보드에서 가져온다 — 같은 자리(API 경계)에서 묻고, 같은 채점기로 채점해야 스코어보드의 ✅ · ❌와 나란히 놓을 수 있다
from scoreboard import GOLDEN, ask, grade_chain


async def main(args: argparse.Namespace) -> int:
    with GOLDEN.open(encoding="utf-8") as f:
        truth = {row["question"]: row["answer"] for row in csv.DictReader(f)}
    if args.question not in truth:
        print("골든 데이터셋에 없는 문항입니다. 정답이 있어야 채점할 수 있습니다.")
        return 2

    slots = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=300) as client:

        async def one() -> dict:
            async with slots:
                return await ask(client, args.question)

        replies = await asyncio.gather(*(one() for _ in range(args.n)))

    answers = [reply["answer"] for reply in replies if reply["error"] is None and reply["answer"]]
    grades = await grade_chain.abatch([{"question": args.question, "answer": answer, "ground_truth": truth[args.question]} for answer in answers])
    wrong = [" ".join(answer.split()) for answer, grade in zip(answers, grades, strict=True) if not grade.correctness]
    failed = f" · 요청 실패 {args.n - len(answers)}" if len(answers) < args.n else ""
    print(f"{args.question}\n정답 {len(answers) - len(wrong)}/{args.n}{failed}")
    for answer in sorted(set(wrong), key=wrong.count, reverse=True):  # 어떻게 틀렸는지 본다 — 같은 답은 묶어서
        print(f"  ❌ {wrong.count(answer)}번  {answer[:90]}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", help="골든 데이터셋에 있는 문항 그대로")
    parser.add_argument("-n", type=int, default=20, help="몇 번 물을까 (기본 20)")
    parser.add_argument("--concurrency", type=int, default=4, help="한꺼번에 몇 개씩 보낼까 (기본 4 — 스코어보드의 부하 측정과 같다)")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
