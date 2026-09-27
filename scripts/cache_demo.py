"""7.1 — 프롬프트 캐시 적중 확인기.

    uv run python scripts/cache_demo.py               # 같은 질문 3연속 → cache_read_tokens 가 움직이는가
    uv run python scripts/cache_demo.py --turns 5     # 멀티턴(같은 세션) → 히스토리 트리밍 × 캐시 상호작용

OpenAI 자동 프롬프트 캐싱은 "1,024 토큰 이상의 동일 프리픽스"에만 적중하고, 적중한 입력 토큰은 75% 할인된다.
서비스가 응답에 실어 주는 usage.cache_read_tokens 가 0인지 아닌지가 곧 증명이다.
"""

import argparse
import json
import os
import uuid

import httpx

BASE = os.environ.get("BASE_URL", "http://localhost:8000")
Q = "국내 출장 시 1일 식비 기준은 얼마인가요?"
FOLLOWUPS = [
    "해외 출장은 어떻게 되나요?",
    "법인카드 정산 기한은요?",
    "비밀번호 규칙도 알려주세요.",
    "소프트웨어 설치는 어떻게 신청하나요?",
    "연차 휴가 신청 방법도 알려주세요.",
]


def show(tag: str, d: dict) -> dict:
    if "error" in d:
        print(f"{tag:<16} ❌ {d['error'].get('type')}: {d['error'].get('message', '')[:100]}")
        return d
    u = d["usage"]
    print(
        f"{tag:<16} input={u['input_tokens']:>6}  cache_read={u['cache_read_tokens']:>5}  "
        f"cost=${d['cost_usd']:.5f}  latency={d['latency_s']:.1f}s"
    )
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=0, help="멀티턴 세션 길이 (0이면 같은 질문 반복)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()

    out: list[dict] = []
    with httpx.Client(timeout=None, base_url=args.base) as c:
        if args.turns:
            sid = str(uuid.uuid4())
            for i, m in enumerate([Q] + FOLLOWUPS[: args.turns - 1], 1):
                out.append(show(f"턴 {i}", c.post("/chat", json={"message": m, "session_id": sid}).json()))
        else:
            for i in range(1, args.repeats + 1):
                out.append(show(f"동일 질문 {i}회", c.post("/chat", json={"message": Q}).json()))
    ok = [d for d in out if "usage" in d]
    hits = sum(1 for d in ok if d["usage"]["cache_read_tokens"] > 0)
    print(
        json.dumps(
            {
                "requests": len(out),
                "errors": len(out) - len(ok),
                "with_cache_hit": hits,
                "first_cost": ok[0]["cost_usd"] if ok else None,
                "last_cost": ok[-1]["cost_usd"] if ok else None,
                "max_cache_read": max((d["usage"]["cache_read_tokens"] for d in ok), default=0),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
