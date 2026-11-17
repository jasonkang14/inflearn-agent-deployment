"""꼬리 질문이 이어지는 대화 하나를 배포된 서비스에 통과시켜 대화 스코어보드에 한 줄을 남긴다 (4.1).

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/conversation_scoreboard.py "4.1 prompt caching"

옵션: --limit N (앞 N턴) · --note · --csv 경로 (시험 삼아 돌릴 때)

- datasets/conversation_golden.csv의 턴을 session_id 하나로 차례대로 보낸다. "식비는요?" 같은 꼬리 질문은 앞 턴을 봐야 풀린다.
- 꼬리 질문은 모두 바로 앞 두 턴 안을 가리킨다 → 최근 3턴만 보내도 풀 수 있어야 한다. 더 먼 턴을 가리키는 질문은 일부러 넣지 않았다.
- 채점기는 scoreboard.py와 같다. 꼬리 질문만 주면 채점기가 뜻을 모르므로 풀어 쓴 질문(standalone)을 준다.
- 턴마다 입력 토큰과 캐시에서 읽은 토큰은 cache_check.py와 같은 방식으로 LangSmith에서 읽는다.
- 검색 recall은 세지 않는다. 대화에서는 앞 턴의 검색 결과로 답하는 게 정상이다 — 고른 문서는 근거 파일(sources)에만 남긴다.
"""

import argparse
import asyncio
import csv
import json
import statistics
from pathlib import Path

import httpx
from langsmith import Client
from langsmith.utils import get_tracer_project

from cache_check import cached, read_llm_calls
from scoreboard import ask, chosen_sources, grade_chain, mean_or_blank, read_roots  # import하면 .env를 읽고 채점기 트레이싱을 끈다

GOLDEN = Path("datasets/conversation_golden.csv")
FIELDS = [
    "stage", "turns", "accuracy", "cost_total_usd",
    "input_tokens", "cached_tokens", "cached_share", "last_turn_input_tokens", "latency_p50_s", "note",
]


async def measure(golden: list[dict]) -> list[dict]:
    """턴을 하나씩 같은 대화로 보내고 채점한 뒤, LangSmith에서 비용·지연·토큰·고른 문서를 읽는다."""
    langsmith = Client()
    project_id = str(langsmith.read_project(project_name=get_tracer_project()).id)

    rows, session_id = [], None
    async with httpx.AsyncClient(timeout=300) as client:
        for ex in golden:
            row = {"turn": int(ex["turn"]), "question": ex["question"], **await ask(client, ex["question"], session_id)}
            row |= {"correct": 0, "reasoning": ""}
            session_id = session_id or row["session_id"]  # 첫 턴에 서버가 연 대화를 끝까지 이어 간다
            if row["error"] is None and row["answer"]:
                grade = await grade_chain.ainvoke({"question": ex["standalone"], "answer": row["answer"], "ground_truth": ex["answer"]})
                row |= {"correct": grade.correctness, "reasoning": grade.reasoning}
            rows.append(row)
            mark = "⚠️" if row["error"] else ("✅" if row["correct"] else "❌")
            print(f"{row['turn']:2d}/{len(golden)} {mark}  {ex['question']}")

    ok = [(row, ex) for row, ex in zip(rows, golden, strict=True) if row["error"] is None]
    if not ok:
        return rows
    roots = await read_roots(langsmith, project_id, [row["run_id"] for row, _ in ok])
    calls = await asyncio.gather(*(read_llm_calls(langsmith, project_id, row["run_id"]) for row, _ in ok))
    for (row, _), llm_runs in zip(ok, calls, strict=True):
        run = roots.get(row["run_id"])
        row["cost_usd"] = float(run.total_cost) if run and run.total_cost is not None else None
        row["latency_s"] = run.latency_seconds if run else None
        row["input_tokens"] = sum(r.prompt_tokens or 0 for r in llm_runs)  # 이 턴의 모든 LLM 호출(도구 안 호출 포함)
        row["cached_tokens"] = sum(cached(r) for r in llm_runs)
        row["sources"] = sorted(await chosen_sources(langsmith, project_id, row["run_id"]))
    return rows


def print_turns(rows: list[dict]) -> None:
    """턴마다 입력이 어떻게 늘어나는지 — 자르지 않으면 계속 늘고, 자르면 어느 턴부터 멈춘다."""
    print("\n 턴  채점   입력 토큰  캐시에서 읽음        비용")
    for row in rows:
        mark = "⚠️" if row["error"] else ("✅" if row["correct"] else "❌")
        if row["error"]:
            print(f"{row['turn']:3d}  {mark}  {row['error']}")
            continue
        cost = f"${row['cost_usd']:.6f}" if row.get("cost_usd") is not None else "-"
        print(f"{row['turn']:3d}  {mark}  {row['input_tokens']:>10,}  {row['cached_tokens']:>13,}  {cost:>10}")


def main(args: argparse.Namespace) -> int:
    with GOLDEN.open(encoding="utf-8") as f:
        golden = list(csv.DictReader(f))[: args.limit]

    rows = asyncio.run(measure(golden))
    ok = [r for r in rows if r["error"] is None]
    if not ok:
        print("모든 턴이 실패했습니다 — 서버 로그를 보세요. 기록하지 않습니다.")
        return 1
    print_turns(rows)

    note = args.note
    if len(ok) < len(rows):  # 실패한 턴: 정확도에는 0, 비용·토큰 합계에서는 빠진다 → note에 남긴다
        note = f"{note} | errors={len(rows) - len(ok)}/{len(rows)}".strip(" |")
    costs = [r["cost_usd"] for r in ok if r["cost_usd"] is not None]
    input_tokens = sum(r["input_tokens"] for r in ok)
    cached_tokens = sum(r["cached_tokens"] for r in ok)
    line = {
        "stage": args.stage,
        "turns": len(rows),
        "accuracy": round(statistics.mean(r["correct"] for r in rows), 4),
        "cost_total_usd": round(sum(costs), 6) if costs else "",  # 대화 하나 전체의 비용
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "cached_share": round(cached_tokens / input_tokens, 3) if input_tokens else "",
        "last_turn_input_tokens": ok[-1]["input_tokens"],  # 대화가 길어질수록 한 턴이 얼마나 무거워졌나
        "latency_p50_s": mean_or_blank([r["latency_s"] for r in ok], 3, statistics.median),
        "note": note,
    }

    is_new = not args.csv.exists()
    with args.csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(line)

    evidence = Path("data/evidence") / f"{args.stage.replace(' ', '_').replace('/', '-')}.jsonl"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    print(f"\n{json.dumps(line, ensure_ascii=False)}\n→ {args.csv} · 턴별 근거 {evidence}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", help='예: "4.1 prompt caching"')
    parser.add_argument("--note", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--csv", type=Path, default=Path("datasets/conversation_scoreboard.csv"))
    raise SystemExit(main(parser.parse_args()))
