"""6.2 — 골든 데이터셋을 '배포된 서비스'에 통과시켜 스코어보드 한 줄을 남긴다 (7.x·8.1·9.1·10.2에서 재사용).

노트북(이전 강의)과 같은 채점 방식(LLM-as-judge + source recall)이지만, 측정 지점이 프로세스 내부가
아니라 **API 경계**다 — 사용자가 겪는 그대로를 잰다: 비용·p50 지연·TTFT·RPS·정확도·검색 recall.
비용도 클라이언트가 재계산하지 않는다 — 서비스가 done 이벤트에 실어주는 cost_usd를 쓴다.

사용법:
    uv run python scripts/scoreboard_api.py "6.2 baseline" --note "플래그 전부 off, workers=1"
    uv run python scripts/scoreboard_api.py "8.1 semantic-cache (warm)" --no-rps
옵션: --limit N (문항 수) · --no-rps (hey 생략) · --bypass-cache (X-Cache-Bypass: 1, 8.1~) · --hey-bypass-cache (hey만 우회, 10.2) · --csv 경로 · --hey-n/--hey-c
근거: 문항별 결과 JSONL과 hey 원본을 data/evidence/ 에 남긴다.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import httpx
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.config import ROOT

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from utils import scoreboard  # noqa: E402

GOLDEN = ROOT / "datasets" / "sampled_golden_dataset.csv"
EVIDENCE = ROOT / "data" / "evidence"


class Grade(BaseModel):
    correctness: int = Field(description="정답이면 1, 아니면 0")
    reasoning: str = Field(description="한 문장 근거")


JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a teacher grading a quiz. You are given a question, the student's answer, and the reference answer.
Grade correctness as 1 if the student's answer contains the key facts of the reference answer (wording may differ), else 0.
Extra polite phrasing is fine. Missing or contradicting key facts (numbers, names, conditions) is 0.""",
        ),
        ("user", "Question: {question}\nReference answer: {reference}\nStudent answer: {answer}"),
    ]
)


def ask(client: httpx.Client, base: str, question: str, bypass_cache: bool) -> dict:
    """스트리밍 엔드포인트로 한 문항 — TTFT와 done(비용·sources)을 함께 얻는다.

    실패(HTTP 4xx/5xx · 연결 끊김)는 예외로 전체 측정을 멈추지 않고 error에 담아 돌려준다 — 한 문항 때문에
    앞 문항의 LLM 비용을 버리지 않게. 집계에서 그 문항은 오답(0)으로 세고, 비용·지연 평균에서는 뺀다.
    """
    headers = {"X-Cache-Bypass": "1"} if bypass_cache else {}
    t0 = time.perf_counter()
    ttft = done = error = None
    tokens: list[str] = []
    try:
        with client.stream("POST", f"{base}/chat/stream", json={"message": question}, headers=headers) as res:
            if res.status_code >= 400:
                error = {"type": "http_error", "status": res.status_code}
            for line in res.iter_lines() if error is None else []:
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[len("data: ") :])
                if ev["type"] == "token":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    tokens.append(ev["content"])
                elif ev["type"] == "done":
                    done = ev
                elif ev["type"] == "error":
                    error = ev
    except httpx.TransportError as exc:
        error = {"type": type(exc).__name__}
    if done is None and error is None:
        error = {"type": "no_done_event"}  # 스트림이 done 없이 끝났다 — 서버가 도중에 죽은 것
    return {"answer": "".join(tokens), "ttft_s": ttft, "total_s": time.perf_counter() - t0, "done": done or {}, "error": error}


def measure_rps(question: str, base: str, out_path, n: int, c: int, bypass_cache: bool = False) -> float | None:
    env = {**os.environ, "BASE_URL": base}
    if bypass_cache:  # 10.2: hey는 같은 질문을 반복한다 → 캐시가 켜져 있으면 '캐시 적중 처리량'을 잰다. 콜드 처리량은 우회해서
        env["HEY_HEADER"] = "X-Cache-Bypass: 1"
    try:
        r = subprocess.run(
            [str(ROOT / "scripts" / "hey.sh"), question, str(n), str(c), "/chat", str(out_path)],
            capture_output=True, text=True, env=env, timeout=900,
        )
    except Exception as exc:
        print(f"  hey 실행 실패: {exc}")
        return None
    line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
    print(f"  hey: {line}")
    for part in line.split():
        if part.startswith("rps="):
            try:
                return float(part.split("=", 1)[1])
            except ValueError:
                return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help='예: "6.2 baseline"')
    ap.add_argument("--note", default="")
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-rps", action="store_true")
    ap.add_argument("--bypass-cache", action="store_true", help="시맨틱 캐시 우회 (8.1~ 콜드 측정)")
    ap.add_argument("--hey-bypass-cache", action="store_true", help="부하 테스트(hey)만 캐시 우회 — 골든은 캐시를 채우고 RPS는 콜드 처리량 (10.2)")
    ap.add_argument("--hey-n", type=int, default=8)
    ap.add_argument("--hey-c", type=int, default=4)
    ap.add_argument("--csv", default=scoreboard.SCOREBOARD_PATH)
    args = ap.parse_args()

    df = pd.read_csv(GOLDEN)
    if args.limit:
        df = df.head(args.limit)
    judge = JUDGE_PROMPT | ChatOpenAI(model="gpt-4.1", temperature=0).with_structured_output(Grade)

    rows = []
    print(f"[{args.stage}] 골든 {len(df)}문항을 API({args.base})로 통과시킵니다…")
    with httpx.Client(timeout=None) as client:
        for i, r in df.iterrows():
            res = ask(client, args.base, r["question"], args.bypass_cache)
            done, answer = res["done"], res["answer"]
            sources = done.get("sources", []) or []
            grade = (
                judge.invoke({"question": r["question"], "reference": r["answer"], "answer": answer})
                if answer and not res["error"] else Grade(correctness=0, reasoning=f"요청 실패: {res['error']}" if res["error"] else "빈 응답")
            )
            gold_sources = str(r["source"]).split("/")
            rows.append(
                {
                    "question": r["question"], "answer": answer, "reference": r["answer"],
                    "gold_source": r["source"], "sources": sources,
                    "recall_strict": int(str(r["source"]) in sources),
                    "recall_lenient": int(any(g in sources for g in gold_sources)),
                    "correct": int(grade.correctness), "reasoning": grade.reasoning,
                    "ttft_s": res["ttft_s"], "total_s": res["total_s"],
                    "server_latency_s": done.get("latency_s"), "cost_usd": done.get("cost_usd", 0.0) or 0.0,
                    "cache_read_tokens": (done.get("usage") or {}).get("cache_read_tokens"),
                    "model": done.get("model"), "difficulty": done.get("difficulty"),
                    "cache_hit": done.get("cache_hit"), "worker_pid": done.get("worker_pid"),
                    "request_id": done.get("request_id"), "error": res["error"],
                }
            )
            mark = "⚠" if rows[-1]["error"] else ("✓" if rows[-1]["correct"] else "✗")  # ⚠ = 요청 실패(오답과 구분)
            print(
                f"  {i + 1:>2}/{len(df)} {mark} recall={rows[-1]['recall_strict']} ttft={res['ttft_s'] or 0:.2f}s "
                f"total={res['total_s']:.2f}s ${rows[-1]['cost_usd']:.5f} :: {str(r['question'])[:32]}"
            )

    ok = [x for x in rows if not x["error"]]  # 실패한 문항: 정확도·recall에는 0으로 남기고, 비용·지연 평균에서는 뺀다
    if not ok:
        print("모든 문항이 실패했습니다 — 서버 로그를 확인하세요. 스코어보드에 기록하지 않습니다.")
        return 1
    cost = statistics.mean(x["cost_usd"] for x in ok)
    p50 = statistics.median(x["total_s"] for x in ok)
    ttfts = [x["ttft_s"] for x in ok if x["ttft_s"]]
    ttft = statistics.median(ttfts) if ttfts else None
    acc = statistics.mean(x["correct"] for x in rows)
    rec_strict = statistics.mean(x["recall_strict"] for x in rows)
    rec_lenient = statistics.mean(x["recall_lenient"] for x in rows)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    slug = args.stage.replace(" ", "_").replace("/", "-")
    (EVIDENCE / f"golden-{slug}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8"
    )

    rps = None
    if not args.no_rps:
        print(f"  부하 테스트(hey -n {args.hey_n} -c {args.hey_c})…")
        rps = measure_rps(df.iloc[0]["question"], args.base, EVIDENCE / f"hey-{slug}.txt", args.hey_n, args.hey_c,
                          bypass_cache=args.bypass_cache or args.hey_bypass_cache)

    note = args.note or ""
    if rps is not None and (args.bypass_cache or args.hey_bypass_cache):
        note = (note + " | hey=bypass").strip(" |")  # 이 RPS가 콜드 처리량이라는 표시 — 행만 봐도 알 수 있게
    if rec_lenient != rec_strict:
        note = (note + f" | recall(lenient)={rec_lenient:.3f}").strip(" |")
    if len(ok) < len(rows):
        note = (note + f" | errors={len(rows) - len(ok)}/{len(rows)}").strip(" |")
    row = scoreboard.record(
        args.stage,
        cost_usd=round(cost, 6),
        latency_p50_s=round(p50, 3),
        ttft_s=round(ttft, 3) if ttft else None,
        rps=rps,
        accuracy=round(acc, 4),
        retrieval_recall=round(rec_strict, 4),
        note=note,
        path=args.csv,
    )
    print("\nSCOREBOARD", json.dumps(row, ensure_ascii=False))
    print(f"근거: {EVIDENCE}/golden-{slug}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
