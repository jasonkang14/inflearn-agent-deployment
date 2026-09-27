"""10.1 — 장애 주입 → 재시도·폴백 확인.

서버를 `FAULT_INJECT=rate_limit:0.5`(주 모델 호출의 50%가 429)로 띄운 뒤, FALLBACKS off/on 을 각각 재서 비교한다.

    uv run python scripts/fallback_demo.py [--n 6] [--concurrency 3]     # 서비스 수준: 200/500 비율 + 실제 답한 모델
    uv run python scripts/fallback_demo.py --naive                      # 고장: 노트북식 with_fallbacks 를 create_agent 에 넘기면?
    uv run python scripts/fallback_demo.py --llm-only                   # 참고: LLM 단독(도구 없음)에서는 with_fallbacks 가 잘 된다
"""

import argparse
import asyncio
import json
import os
import sys
import warnings

import httpx

from app.config import ROOT

warnings.filterwarnings("ignore")
BASE = os.environ.get("BASE_URL", "http://localhost:8000")
Q = "국내 출장 시 1일 식비 기준은 얼마인가요?"


async def one(client: httpx.AsyncClient, i: int) -> dict:
    try:
        r = await client.post(f"{BASE}/chat", json={"message": Q}, headers={"X-Cache-Bypass": "1"})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        return {"i": i, "status": r.status_code, "model": body.get("model"), "latency_s": body.get("latency_s"),
                "error": (body.get("error") or {}).get("message", "")[:90] if r.status_code >= 400 else None}
    except Exception as exc:
        return {"i": i, "status": "exception", "error": f"{type(exc).__name__}: {exc}"[:90]}


async def service_demo(n: int, concurrency: int) -> None:
    async with httpx.AsyncClient(timeout=None) as c:
        results = []
        for start in range(0, n, concurrency):
            results.extend(await asyncio.gather(*[one(c, i) for i in range(start, min(start + concurrency, n))]))
    ok = sum(1 for r in results if r["status"] == 200)
    for r in results:
        print(f"  req {r['i']}: {r['status']}  model={r.get('model')}  latency={r.get('latency_s')}  {r.get('error') or ''}")
    print(json.dumps({"n": len(results), "ok_2xx": ok, "failed": len(results) - ok,
                      "models": sorted({r.get("model") for r in results if r.get("model")})}, ensure_ascii=False))


def naive_demo() -> None:
    """이전 강의(최적화) 노트북에서 잘 되던 `primary.with_retry(...).with_fallbacks([backup])`를 에이전트에 넣으면?"""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    from app.agent import create_inhouse_agent
    from app.config import get_settings

    settings = get_settings()
    primary = ChatOpenAI(model=settings.llm_model, max_retries=0)
    backup = ChatOpenAI(model=settings.small_llm_model)
    resilient = primary.with_retry(stop_after_attempt=2).with_fallbacks([backup])
    agent = create_inhouse_agent(settings, llm=resilient)
    print("[1] create_agent(model=with_fallbacks(...)) — 생성 성공 (여기까지는 노트북과 같다)")
    try:
        agent.invoke({"messages": [HumanMessage(content=Q)]})
        print("[2] invoke 성공 (?)")
    except Exception as exc:
        print(f"[2] invoke 실패 — {type(exc).__name__}: {exc}")
        print("    → 도구를 쓰는 에이전트는 모델에 bind_tools 가 필요하다. 감싼 Runnable에는 없다. LangChain 1.x에서는 미들웨어로 (app/reliability.py)")


def llm_only_demo() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from langchain_openai import ChatOpenAI

    from app.config import get_settings

    settings = get_settings()
    broken_primary = ChatOpenAI(model=settings.llm_model, api_key="sk-invalid-key-for-outage-demo", max_retries=0)
    backup = ChatOpenAI(model=settings.small_llm_model)
    print("[1] 주 모델만: ", end="")
    try:
        broken_primary.invoke("한 줄로 답하세요: 폴백이 동작하나요?")
    except Exception as exc:
        print(f"실패 — {type(exc).__name__}")
    print("[2] with_fallbacks: ", end="")
    print(f"성공 (백업 모델 응답) — {broken_primary.with_fallbacks([backup]).invoke('한 줄로 답하세요: 폴백이 동작하나요?').content[:60]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--llm-only", action="store_true")
    args = ap.parse_args()
    if args.naive:
        naive_demo()
    elif args.llm_only:
        llm_only_demo()
    else:
        asyncio.run(service_demo(args.n, args.concurrency))
    return 0


if __name__ == "__main__":
    sys.exit(main())
