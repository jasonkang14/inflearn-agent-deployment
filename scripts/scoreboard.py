"""골든 14문항을 배포된 서비스에 통과시켜 스코어보드에 한 줄을 남긴다 (3.4).

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/scoreboard.py "3.4 baseline" --note "compose, 워커 1"

옵션: --limit N (앞 N문항) · --no-rps (부하 측정 생략) · --csv 경로 (시험 삼아 돌릴 때) · --runs N (N번 돌려 평균, 4.1)

- 사용자와 같은 자리, API 경계에서 부른다. 에이전트를 직접 import하지 않는다.
- 정확도·recall·비용·지연은 1.1 노트북과 정의가 같다 → 그 숫자와 나란히 놓을 수 있다.
"""

import argparse
import asyncio
import csv
import json
import os
import re
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.utils import get_tracer_project
from pydantic import BaseModel, Field

load_dotenv()
# 채점기 호출이 서비스 트레이스 사이에 섞이지 않게 한다. 트레이스를 읽는 건 그대로 된다 (서비스는 자기 환경에서 따로 올린다)
os.environ["LANGSMITH_TRACING"] = "false"

URL = "http://localhost:8000/chat/stream"
GOLDEN = Path("datasets/sampled_golden_dataset.csv")
FIELDS = ["stage", "cost_usd", "latency_p50_s", "ttft_s", "rps", "accuracy", "retrieval_recall", "note"]


class Grade(BaseModel):
    correctness: int = Field(description="1 if correct else 0")
    reasoning: str = Field(description="step-by-step reasoning")


GRADER_INSTRUCTIONS = """You are a teacher grading a quiz. You will be given a QUESTION, the GROUND TRUTH RESPONSE, and the STUDENT RESPONSE.
Grade ONLY on factual accuracy relative to the ground truth. correctness=1 if it meets the criteria, else 0."""
grade_chain = ChatPromptTemplate.from_messages(
    [("system", GRADER_INSTRUCTIONS), ("human", "QUESTION: {question}\nANSWER: {answer}\nGROUND TRUTH: {ground_truth}")]
) | ChatOpenAI(model="gpt-5.4", temperature=1).with_structured_output(Grade)


async def ask(client: httpx.AsyncClient, question: str, session_id: str | None = None) -> dict:
    """한 문항을 브라우저와 같은 스트림으로 부른다. 실패는 예외 대신 값으로 돌려준다 — 한 문항 때문에 앞 문항의 비용을 버리지 않게.

    타이머는 LangSmith가 못 보는 것에만 쓴다: 첫 글자가 사용자에게 닿은 시각, 사용자가 기다린 전체 시간.
    """
    start = time.perf_counter()
    ttft, run_id, error, event = None, None, None, None
    tokens = []
    try:
        async with client.stream("POST", URL, json={"message": question, "session_id": session_id}) as res:
            if res.status_code != 200:
                error = f"HTTP {res.status_code}"
            async for line in res.aiter_lines():
                if line.startswith("event: "):
                    event = line.removeprefix("event: ")
                elif line.startswith("data: "):
                    data = json.loads(line.removeprefix("data: "))
                    if event == "token":
                        ttft = ttft or time.perf_counter() - start
                        tokens.append(data)
                    elif event == "session":
                        session_id = data["session_id"]  # 4.1: 대화를 이어 갈 때 다음 턴에 그대로 보낸다
                    elif event == "done":
                        run_id = data["run_id"]
    except httpx.HTTPError as exc:
        error = type(exc).__name__
    if run_id is None and error is None:
        error = "done 없이 끝남"  # 서버가 도중에 죽었다
    return {"answer": "".join(tokens), "run_id": run_id, "ttft_s": ttft, "api_total_s": time.perf_counter() - start, "session_id": session_id, "error": error}


async def read_roots(client: Client, project_id: str, run_ids: list[str]) -> dict:
    """비용·지연은 LangSmith에서 읽는다. 하위 런까지 합치는 데 몇 초 걸린다 — 전부 success이고 3초 뒤에도 같으면 확정 (1.1과 같은 규칙).

    1분이 지나도 확정이 안 되면 있는 값으로 간다 — 측정을 멈추지 않는다.
    """
    previous, runs = None, {}
    for _ in range(20):
        page = await client.runs.query(
            project_ids=[project_id],
            ids=run_ids,
            selects=["ID", "STATUS", "LATENCY_SECONDS", "TOTAL_COST"],
            include_subtree_usage=True,  # 루트 런의 total_cost에 하위 LLM 호출 비용까지 합친다 — 없으면 None
        )
        runs = {run.id: run for run in page.items}
        current = {run.id: (run.status, run.total_cost) for run in runs.values()}
        if len(runs) == len(run_ids) and all(status == "success" for status, _ in current.values()) and current == previous:
            break
        previous = current
        await asyncio.sleep(3)
    return runs


async def chosen_sources(client: Client, project_id: str, run_id: str) -> set[str]:
    """에이전트가 고른 문서 — FAQ로 답했으면 FAQ, 아니면 get_document_name의 결과 (1.1과 같은 정의, 읽는 곳만 트레이스)."""
    page = await client.runs.query(project_ids=[project_id], trace_id=run_id, run_type="tool", selects=["NAME", "OUTPUTS"])
    sources = set()
    for run in page.items:
        content = str((run.outputs or {}).get("output", {}).get("content"))
        # 도구 결과는 JSON("is_in_faq": false) 또는 Document가 들어 있으면 파이썬 표기('is_in_faq': True)로 남는다 — 둘 다 잡는다
        if run.name == "check_faq" and re.search(r"is_in_faq['\"]: true", content, re.IGNORECASE):
            sources.add("employee_benefits_and_welfare_faq")
        elif run.name == "get_document_name":
            sources.add(content.strip())
    return sources


async def measure_rps(client: httpx.AsyncClient, questions: list[str], total: int = 8, concurrency: int = 4) -> float | None:
    """동시 4명으로 8개를 보내 초당 몇 개 끝나는지 잰다."""
    slots = asyncio.Semaphore(concurrency)

    async def one(question: str) -> dict:
        async with slots:
            return await ask(client, question)

    start = time.perf_counter()
    results = await asyncio.gather(*(one(questions[i % len(questions)]) for i in range(total)))
    succeeded = sum(r["error"] is None for r in results)
    return round(succeeded / (time.perf_counter() - start), 3) if succeeded else None


def mean_or_blank(values: list, digits: int, how=statistics.mean):
    values = [v for v in values if v is not None]
    return round(how(values), digits) if values else ""


async def measure(golden: list[dict], runs: int, no_rps: bool) -> tuple[list[dict], float | None]:
    """문항을 하나씩 부르고 채점한 뒤, LangSmith에서 비용·지연·고른 문서를 읽는다. 이걸 runs번 하고, 마지막에 부하를 잰다."""
    langsmith = Client()
    project_id = str(langsmith.read_project(project_name=get_tracer_project()).id)

    rows = []
    async with httpx.AsyncClient(timeout=300) as client:  # 도구 단계 내내 조용한 스트림이 있다 — httpx 기본 5초면 끊긴다
        # 4.1: 답도 채점도 매번 조금씩 다르다 → 같은 문항을 runs번 돌려야 한 문항 차이가 흔들림인지 보인다
        for run in range(1, runs + 1):
            if runs > 1:
                print(f"── {run}/{runs}회")
            for i, ex in enumerate(golden, 1):
                row = {"question": ex["question"], **await ask(client, ex["question"]), "correct": 0, "reasoning": "", "hit": 0, "run": run}
                if row["error"] is None and row["answer"]:
                    grade = await grade_chain.ainvoke({"question": ex["question"], "answer": row["answer"], "ground_truth": ex["answer"]})
                    row |= {"correct": grade.correctness, "reasoning": grade.reasoning}
                rows.append(row)
                mark = "⚠️" if row["error"] else ("✅" if row["correct"] else "❌")  # ⚠️ 요청 실패 — 오답과 구분한다
                print(f"{i:2d}/{len(golden)} {mark}  {ex['question']}")

        ok_ids = [r["run_id"] for r in rows if r["error"] is None]
        if not ok_ids:
            return rows, None

        roots = await read_roots(langsmith, project_id, ok_ids)
        for row, ex in zip(rows, golden * runs, strict=True):
            if row["error"] is None:
                run = roots.get(row["run_id"])
                row["cost_usd"] = float(run.total_cost) if run and run.total_cost is not None else None
                row["latency_s"] = run.latency_seconds if run else None
                row["sources"] = sorted(await chosen_sources(langsmith, project_id, row["run_id"]))
                row["hit"] = int(bool(set(ex["source"].split("/")) & set(row["sources"])))

        rps = None if no_rps else await measure_rps(client, [ex["question"] for ex in golden])
    return rows, rps


def main(args: argparse.Namespace) -> int:
    with GOLDEN.open(encoding="utf-8") as f:
        golden = list(csv.DictReader(f))[: args.limit]

    rows, rps = asyncio.run(measure(golden, args.runs, args.no_rps))

    ok = [r for r in rows if r["error"] is None]
    if not ok:
        print("모든 문항이 실패했습니다 — 서버 로그를 보세요. 기록하지 않습니다.")
        return 1

    note = args.note
    if len(ok) < len(rows):  # 실패한 문항: 정확도·recall에는 0으로 남기고, 비용·지연에서는 뺀다 (실패에 $0을 넣으면 평균이 거짓으로 싸진다)
        note = f"{note} | errors={len(rows) - len(ok)}/{len(rows)}".strip(" |")
    if args.runs > 1:  # 평균 옆에 회마다의 정답 수를 남긴다 — 폭을 봐야 다른 줄과의 차이를 믿을 수 있다
        counts = [sum(r["correct"] for r in rows if r["run"] == n) for n in range(1, args.runs + 1)]
        note = f"{note} | {args.runs}회 정답 {' · '.join(map(str, counts))}".strip(" |")
    line = {
        "stage": args.stage,
        "cost_usd": mean_or_blank([r["cost_usd"] for r in ok], 6),
        "latency_p50_s": mean_or_blank([r["latency_s"] for r in ok], 3, statistics.median),
        "ttft_s": mean_or_blank([r["ttft_s"] for r in ok], 3, statistics.median),
        "rps": rps if rps is not None else "",
        "accuracy": round(statistics.mean(r["correct"] for r in rows), 4),
        "retrieval_recall": round(statistics.mean(r["hit"] for r in rows), 4),
        "note": note,
    }

    is_new = not args.csv.exists()
    with args.csv.open("a", newline="", encoding="utf-8") as f:  # 덮어쓰지 않고 추가한다 — 재측정 이력도 남긴다
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(line)

    # 평균 아래의 문항을 읽는 근거 — data/는 git에 올리지 않는다
    evidence = Path("data/evidence") / f"{args.stage.replace(' ', '_').replace('/', '-')}.jsonl"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    print(f"\n{json.dumps(line, ensure_ascii=False)}\n→ {args.csv} · 문항별 근거 {evidence}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", help='예: "3.3 baseline"')
    parser.add_argument("--note", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-rps", action="store_true")
    parser.add_argument("--csv", type=Path, default=Path("datasets/scoreboard.csv"))
    parser.add_argument("--runs", type=int, default=1, help="같은 문항을 N번 돌려 평균을 낸다 (4.1)")
    raise SystemExit(main(parser.parse_args()))
