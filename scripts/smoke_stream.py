"""4장 검증 — SSE 스트림 스모크 테스트 + TTFT(첫 토큰까지 시간) 측정기.

클라이언트 팀에 넘겨줄 소비 예제(와이어 포맷·이벤트 종류)이자, 스트리밍 성능 계기판이다.

사용법:
    uv run python scripts/smoke_stream.py "국내 출장 시 1일 식비 기준은 얼마인가요?"
    uv run python scripts/smoke_stream.py "질문" --raw          # 노드 필터 없이 (?raw=1) → 도구 내부 LLM 출력 누출 확인
    uv run python scripts/smoke_stream.py "질문" --session <id> # 같은 세션으로 이어 묻기
출력: 이벤트 타임라인(t · type · 내용) + SUMMARY JSON(ttfp_s=첫 진행 신호(4.2 tool_start), ttft_s=첫 토큰, total_s, tokens, done)

멀티스텝 에이전트에서는 토큰 스트리밍(4.1)보다 진행 이벤트(4.2)가 체감을 더 크게 바꾼다 — 두 숫자를 나란히 본다.
"""

import argparse
import json
import sys
import time

import httpx

BASE = "http://localhost:8000"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="?", default="연차 휴가는 며칠인가요?")
    ap.add_argument("--session", default=None)
    ap.add_argument("--raw", action="store_true", help="노드 필터 없이 (?raw=1)")
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()

    body = {"message": args.message}
    if args.session:
        body["session_id"] = args.session
    url = f"{args.base}/chat/stream" + ("?raw=1" if args.raw else "")

    t0 = time.perf_counter()
    first_signal = first_token = total = None
    tokens: list[str] = []
    done = error = None
    with httpx.stream("POST", url, json=body, timeout=300) as res:
        res.raise_for_status()
        for line in res.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[len("data: ") :])
            t = time.perf_counter() - t0
            kind = ev["type"]
            if kind == "token":
                node = ev.get("node")
                if first_token is None:
                    first_token = t
                tokens.append(ev["content"])
                if len(tokens) <= 5 or node not in (None, "model"):  # 첫 5개 + 누출(model 이외 노드) 토큰만 출력
                    print(f"t={t:6.2f}s  token     {node}:{ev['content']!r}")
            elif kind == "done":
                total = t
                done = ev
                print(f"t={t:6.2f}s  done      answer={''.join(tokens)[:40]!r} cost={ev.get('cost_usd')} sources={ev.get('sources')}")
            elif kind == "error":
                total = t
                error = ev
                print(f"t={t:6.2f}s  error     {json.dumps(ev, ensure_ascii=False)[:120]}")
            else:
                if kind.startswith("tool") and first_signal is None:
                    first_signal = t
                print(f"t={t:6.2f}s  {kind:9s} {json.dumps({k: v for k, v in ev.items() if k != 'type'}, ensure_ascii=False)[:90]}")

    if total is None:
        total = time.perf_counter() - t0
    summary = {
        "ttfp_s": round(first_signal, 3) if first_signal is not None else None,
        "ttft_s": round(first_token, 3) if first_token is not None else None,
        "total_s": round(total, 3),
        "tokens": len(tokens),
        "done": done is not None,
        "error": error,
        "session_id": (done or {}).get("session_id"),
        "cost_usd": (done or {}).get("cost_usd"),
    }
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    if first_token is not None:
        silence = first_signal if first_signal is not None else first_token
        print(
            f"→ 논스트리밍이라면 {total:.1f}s 내내 침묵. 첫 신호 {silence:.2f}s · 첫 토큰(TTFT) {first_token:.2f}s · 전체 {total:.2f}s"
        )
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
