"""요청의 앞부분을 캐시에서 읽었는지 잰다 (prompt-caching).

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/cache_check.py                    # 같은 질문을 새 대화로 3번
    uv run python scripts/cache_check.py --turns 9          # 한 대화에서 9턴
    uv run python scripts/cache_check.py --run-id <run_id>  # 보내지 않고, 이미 끝난 요청을 읽기만 한다

응답에는 토큰 수가 없다. run_id로 LangSmith에서 그 요청의 LLM 호출을 읽는다 (tracing-baseline의 trace_inspect.py와 같은 방식).
"""

import argparse
import asyncio
import uuid

import httpx
from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import get_tracer_project

URL = "http://localhost:8000/chat"
QUESTIONS = [
    "국내 출장 시 1일 식비 기준은 얼마인가요?",
    "해외 출장은 어떻게 되나요?",
    "법인카드 정산 기한은요?",
    "비밀번호 규칙도 알려주세요.",
    "소프트웨어 설치는 어떻게 신청하나요?",
    "연차 휴가 신청 방법도 알려주세요.",
    "동호회 지원금은 얼마까지 받을 수 있나요?",
    "성과 평가는 언제 하나요?",
    "전결권자가 자리에 없으면 어떻게 하나요?",
]


async def read_llm_calls(client: Client, project_id: str, run_id: str) -> list:
    """이 요청이 부른 LLM 호출들을 시작 순서대로. 트레이스는 응답보다 늦게 올라간다 — 루트가 끝났고 3초 뒤에도 같으면 확정 (tracing-baseline과 같은 규칙)."""
    previous, runs = None, []
    for _ in range(20):
        page = await client.runs.query(
            project_ids=[project_id],
            trace_id=run_id,
            selects=["ID", "RUN_TYPE", "STATUS", "START_TIME", "PROMPT_TOKENS", "PROMPT_TOKEN_DETAILS", "TOTAL_COST"],
        )
        runs = list(page.items)
        root = next((r for r in runs if r.id == run_id), None)
        current = sorted((r.id, r.status, r.total_cost) for r in runs)
        if root and root.status != "pending" and current == previous:
            break
        previous = current
        await asyncio.sleep(3)
    return sorted((r for r in runs if r.run_type == "llm"), key=lambda r: r.start_time)


def cached(run) -> int:
    """캐시에서 읽은 입력 토큰. OpenAI가 응답의 usage에 실어 준 값을 LangSmith가 그대로 보관한다."""
    details = run.prompt_token_details
    return (details.raw or {}).get("cache_read", 0) if details else 0


async def main(args: argparse.Namespace) -> None:
    client = Client()
    project_id = str(client.read_project(project_name=get_tracer_project()).id)

    # 한 대화면 session_id 하나로 질문을 이어 가고, 아니면 매번 새 대화로 같은 질문을 보낸다
    session_id = str(uuid.uuid4()) if args.turns else None
    questions = QUESTIONS[: args.turns] if args.turns else QUESTIONS[:1] * args.repeats
    unit = "턴" if args.turns else "번째"

    sent = [(run_id, 200) for run_id in args.run_id]  # --run-id: 스코어보드 JSONL이나 요청 로그에 남은 run_id를 그대로 읽는다
    if not sent:
        async with httpx.AsyncClient(timeout=300) as http:
            for question in questions:
                res = await http.post(URL, json={"message": question, "session_id": session_id})
                sent.append((res.json()["run_id"] if res.status_code == 200 else None, res.status_code))

    # 한글은 터미널에서 두 칸을 차지한다 → 머리글은 아래 숫자 칸에 맞춰 손으로 띄웠다
    print(" " * 10 + "입력 토큰  캐시에서 읽음   첫 호출(캐시/입력)" + " " * 7 + "비용")
    total_input = total_cached = total_cost = 0
    for i, (run_id, status) in enumerate(sent, 1):
        label = f"{i:>{7 - 2 * len(unit)}}{unit}"
        if run_id is None:
            print(f"{label}  HTTP {status}")
            continue
        calls = await read_llm_calls(client, project_id, run_id)
        tokens = sum(r.prompt_tokens or 0 for r in calls)
        hit = sum(cached(r) for r in calls)
        cost = sum(float(r.total_cost or 0) for r in calls)
        first = calls[0]  # 에이전트의 첫 모델 호출 — 지난 대화가 캐시에 남아 있는지는 여기서 갈린다
        print(f"{label}  {tokens:>10,}  {hit:>13,}  {cached(first):>10,} / {first.prompt_tokens:<6,}  ${cost:.6f}")
        total_input, total_cached, total_cost = total_input + tokens, total_cached + hit, total_cost + cost
    print(f"{'합계':>5}  {total_input:>10,}  {total_cached:>13,}  {'':>19}  ${total_cost:.6f}")


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3, help="같은 질문을 새 대화로 몇 번 보낼지")
    parser.add_argument("--turns", type=int, default=0, help="한 대화에서 몇 턴을 이어 갈지 (최대 9)")
    parser.add_argument("--run-id", nargs="+", default=[], help="보내지 않고, 이미 끝난 요청의 run_id를 읽는다")
    asyncio.run(main(parser.parse_args()))
