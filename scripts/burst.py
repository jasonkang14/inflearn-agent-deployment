"""N명이 동시에 POST /chat을 보낸다 — 언제 끝났는지 5초 칸으로 센다 (react-client).

저장소 루트에서, 서버를 띄워 둔 채로:
    uv run python scripts/burst.py 60

질문은 골든 데이터셋을 돌아가며 쓴다(tracing-baseline부터 40문항, 요청마다 새 대화). 요청 하나 ≈ $0.01 → 60명 ≈ $0.6.
처리량(RPS) = 성공한 요청 수 ÷ 마지막 요청이 끝난 시각.
"""

import asyncio
import csv
import statistics
import sys
import time

import httpx

URL = "http://localhost:8000/chat"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60

with open("datasets/service_golden.csv", encoding="utf-8") as f:  # tracing-baseline: 스코어보드와 같은 40문항
    QUESTIONS = [row["question"] for row in csv.DictReader(f)]


async def ask(client: httpx.AsyncClient, i: int, t0: float) -> tuple[int, float]:
    res = await client.post(URL, json={"message": QUESTIONS[i % len(QUESTIONS)]})
    return res.status_code, time.perf_counter() - t0


async def main() -> None:
    async with httpx.AsyncClient(timeout=300, limits=httpx.Limits(max_connections=N)) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(ask(client, i, t0) for i in range(N)))

    done = sorted(t for status, t in results if status == 200)
    print(f"{N}명 동시 · 성공 {len(done)} · 실패 {N - len(done)}")
    for lo in range(0, int(done[-1]) + 5, 5):
        n = sum(lo <= t < lo + 5 for t in done)
        print(f"{lo:>3}~{lo + 5:<3}초 끝 {'█' * n} {n}")
    p90 = done[int(len(done) * 0.9) - 1]
    print(f"중앙값 {statistics.median(done):.1f}초 · p90 {p90:.1f}초 · 마지막 {done[-1]:.1f}초 · 처리량 {len(done) / done[-1]:.2f} RPS")  # tracing-baseline


asyncio.run(main())
