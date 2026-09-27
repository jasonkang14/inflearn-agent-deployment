"""2.3 검증 — 동시 사용자 N명을 흉내내는 초소형 부하 테스트.

사용법:
    uv run python scripts/loadtest.py /demo/chat-blocking 4   # 고장 재현
    uv run python scripts/loadtest.py /chat 4                 # 수리 후
    uv run python scripts/loadtest.py /chat 4 "질문"

측정 방법:
    1) 워밍업 1회로 단일 요청 시간을 재고
    2) 같은 질문 N개를 동시에 보내 전체 소요를 잰다
    → 전체 ≈ 단일 × N 이면 직렬화(이벤트 루프 막힘), 전체 ≈ 단일 이면 병렬

함께 볼 것: 서버가 측정한 처리 시간(latency_s)과 클라이언트 체감 시간의 차이.
이벤트 루프가 막히면 "서버는 3초 걸렸다는데 사용자는 8초 기다리는" 간극이 생긴다
— 그 차이가 큐잉(대기)이다. 대기는 한 명씩 2초 간격으로 쌓이는 '계단'으로, 또는 막힌 루프가
끝난 응답까지 붙잡았다가 한꺼번에 내보내는 '벽'으로 나타난다 — 원인은 같다.
"""

import asyncio
import json
import os
import statistics
import sys
import time

import httpx

BASE = os.environ.get("BASE_URL", "http://localhost:8000")  # 다른 포트면 BASE_URL=… (hey.sh와 같은 방식)
DEFAULT_QUESTION = "연차 휴가는 며칠인가요?"


async def one(client: httpx.AsyncClient, path: str, question: str, i: int, t0: float) -> dict:
    start = time.perf_counter() - t0
    res = await client.post(f"{BASE}{path}", json={"message": question})
    end = time.perf_counter() - t0
    body = res.json() if res.headers.get("content-type", "").startswith("application/json") else {}
    server_s = float(body.get("latency_s") or 0)
    return {
        "i": i,
        "start_s": round(start, 2),
        "end_s": round(end, 2),
        "dur_s": round(end - start, 2),
        "server_s": round(server_s, 2),
        "wait_s": round(end - start - server_s, 2),
        "status": res.status_code,
        "pid": body.get("worker_pid"),
        "cache_hit": body.get("cache_hit"),
    }


async def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "/chat"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    question = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_QUESTION

    async with httpx.AsyncClient(timeout=None) as client:
        print("워밍업 (단일 요청):")
        single = (await one(client, path, question, 0, time.perf_counter()))["dur_s"]
        print(f"  단일 요청 {single:.1f}s")

        print(f"동시 {n}명:")
        t0 = time.perf_counter()
        results = await asyncio.gather(*[one(client, path, question, i, t0) for i in range(n)])
        total = max(r["end_s"] for r in results)

    print(f"  {'요청':>4} {'시작':>6} {'완료':>6} {'체감':>6} {'서버':>6} {'대기':>6}  status")
    for r in sorted(results, key=lambda x: x["end_s"]):
        print(f"  {r['i'] + 1:>4} {r['start_s']:>6.2f} {r['end_s']:>6.2f} {r['dur_s']:>6.2f} {r['server_s']:>6.2f} {r['wait_s']:>6.2f}  {r['status']}")

    ratio = total / single if single else 0
    p50 = statistics.median(r["dur_s"] for r in results)
    print(f"\n[{path}] 단일 {single:.1f}s → 동시 {n}명 전체 {total:.1f}s (단일의 {ratio:.1f}배) · p50 {p50:.1f}s")
    if ratio > n * 0.6:
        print(f"  판정: 직렬화 — 요청이 줄을 선다 (동시 {n}명이 {n}배 가까이 느려짐)")
    else:
        print("  판정: 병렬 — 동시 요청이 겹쳐서 처리된다")
    print(json.dumps({"path": path, "n": n, "single_s": single, "wall_s": total, "p50_s": p50, "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
