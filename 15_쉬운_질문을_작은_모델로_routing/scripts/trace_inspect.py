"""run_id 하나의 트레이스를 쪼개서 시간이 어디로 갔는지 본다 (tracing-baseline).

저장소 루트에서:
    uv run python scripts/trace_inspect.py <run_id>
"""

import asyncio
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta

from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import get_tracer_project

# 여기까지만 본다: tool은 어느 단계인지 보여 주고, llm·retriever가 실제로 기다린 곳이다. chain(노드)은 이들을 감쌀 뿐이다
LEAVES = ("tool", "llm", "retriever")


async def read_trace(client: Client, project_id: str, run_id: str) -> list:
    """트레이스는 응답보다 늦게 올라간다 — 루트가 끝났고, 3초 뒤 다시 읽어도 같으면 확정 (notebook-demo 노트북과 같은 규칙)."""
    previous = None
    for _ in range(20):
        page = await client.runs.query(
            project_ids=[project_id],
            trace_id=run_id,
            min_start_time=datetime.now(UTC) - timedelta(days=30),  # 기본값은 최근 하루뿐이다
            selects=["ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "LATENCY_SECONDS", "METADATA"],
        )
        runs = list(page.items)
        root = next((r for r in runs if r.id == run_id), None)
        current = sorted((r.id, r.status) for r in runs)
        if root and root.status != "pending" and current == previous:
            return runs
        previous = current
        await asyncio.sleep(3)
    sys.exit(f"트레이스를 찾지 못했습니다: {run_id}")


async def main(run_id: str) -> None:
    client = Client()
    project = get_tracer_project()
    project_id = str(client.read_project(project_name=project).id)
    runs = await read_trace(client, project_id, run_id)

    root = next(r for r in runs if r.id == run_id)
    print(f"{project} · {root.name} · {root.status} · {root.latency_seconds:.2f}초\n")

    leaves = sorted((r for r in runs if r.run_type in LEAVES), key=lambda r: r.start_time)
    for r in leaves:
        indent = "" if r.run_type == "tool" else "  "
        model = (r.metadata or {}).get("ls_model_name", "") if r.run_type == "llm" else ""  # model-routing: 이 호출이 어느 모델로 갔나
        print(f"{r.latency_seconds:6.2f}초  {indent}{r.run_type:<10}{r.name}  {model}".rstrip())

    # tool 시간에는 안에서 부른 llm·retriever 시간이 이미 들어 있어서, 두 번 세지 않도록 합계에 넣지 않는다
    total = defaultdict(float)
    count = defaultdict(int)
    for r in leaves:
        if r.run_type != "tool":
            total[r.run_type] += r.latency_seconds
            count[r.run_type] += 1
    print()
    for kind in sorted(total, key=total.get, reverse=True):
        print(f"{kind:<10}{count[kind]}번 · {total[kind]:.2f}초 · 전체의 {total[kind] / root.latency_seconds:.0%}")


if __name__ == "__main__":
    load_dotenv()
    asyncio.run(main(sys.argv[1]))
