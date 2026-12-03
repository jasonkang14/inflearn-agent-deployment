"""서비스에 들어온 요청을 정답 없이 채점한다 (online-eval).

저장소 루트에서:
    uv run python scripts/online_eval.py                 # 최근 60분의 chat 런을 채점하고, 지시문별로 센다
    uv run python scripts/online_eval.py --minutes 10 --show   # 통과하지 못한 질문과 답도 본다

골든 데이터셋에는 정답이 있다. 사용자가 보낸 질문에는 없다. 그래서 정답이 없어도 볼 수 있는 두 가지를 본다.
- helpfulness : 질문에 답했는가. 물은 것 가운데 빠뜨린 부분이 없는가
- groundedness: 답에 적힌 말이 검색해 온 구절에 있는가
채점 기준은 직접 쓰지 않고 openevals(LangChain의 평가 도구 모음)에 있는 것을 쓴다. 채점은 gpt-5.4가 한다.
결과(통과 여부와 이유)는 LangSmith에 그 런의 피드백으로 남긴다. 그래서 다시 돌리면 이미 채점한 런은 다시 채점하지 않는다.
같은 질문이 여러 번 들어왔으면 판으로 나눠서도 센다 — 같은 서비스도 판마다 통과하는 수가 다르다.
"""

import argparse
import asyncio
import datetime
import os

from dotenv import load_dotenv
from langchain_core.messages import convert_to_messages
from langsmith import Client
from langsmith.utils import get_tracer_project
from openevals.llm import create_async_llm_as_judge
from openevals.prompts import RAG_GROUNDEDNESS_PROMPT, RAG_HELPFULNESS_PROMPT

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 채점기 호출이 서비스 트레이스 사이에 섞이지 않게 (스코어보드와 같은 이유)

KEYS = ["helpfulness", "groundedness"]
# openevals의 기준은 어느 서비스에나 쓰는 일반 기준이다. 이 서비스의 규칙(문서에 있는 것만 답한다)을 모르면
# "문서에 없습니다"라는 답을 도움이 안 되는 답으로 채점한다 → 규칙을 채점기에게도 알려 준다
SERVICE_RULE = (
    "The assistant answers employees' questions only from the company's documents. "
    "When the documents do not cover what was asked, the helpful answer is to say so plainly; do not penalize that. "
    "Penalize an answer that skips a part of the question the assistant could have answered, or that answers a different question."
)
judges = {
    "helpfulness": create_async_llm_as_judge(prompt=RAG_HELPFULNESS_PROMPT, system=SERVICE_RULE, feedback_key="helpfulness", model="openai:gpt-5.4"),
    "groundedness": create_async_llm_as_judge(prompt=RAG_GROUNDEDNESS_PROMPT, feedback_key="groundedness", model="openai:gpt-5.4"),
}
# --no-rule: 규칙을 알려 주지 않은 채점기. 규칙이 무엇을 바꾸는지 견줘 볼 때만 쓴다
helpfulness_without_rule = create_async_llm_as_judge(prompt=RAG_HELPFULNESS_PROMPT, feedback_key="helpfulness", model="openai:gpt-5.4")


async def recent_chat_runs(client: Client, project_id: str, minutes: int) -> list:
    """서비스의 요청만 가져온다. tracing-baseline에서 요청마다 붙인 이름("chat")이 여기서 쓰인다 — 채점기나 색인 작업의 런은 이름이 다르다."""
    since = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=minutes)
    page = client.runs.query(
        project_ids=[project_id],
        is_root=True,
        filter='eq(name, "chat")',
        min_start_time=since,
        selects=["ID", "INPUTS", "OUTPUTS", "METADATA", "FEEDBACK_STATS", "STATUS", "START_TIME"],
    )
    return [run async for run in page]  # 다음 쪽이 있으면 이어서 가져온다


async def grade(client: Client, project_id: str, run, slots: asyncio.Semaphore, rule: bool) -> tuple[dict, dict]:
    """런 하나를 채점해서 피드백으로 남긴다. 근거는 그 요청의 트레이스에서 읽는다 — 도구가 돌려준 구절이 거기 있다."""
    async with slots:
        question = run.inputs["messages"][-1]["content"]
        answer = convert_to_messages(run.outputs["messages"])[-1].text
        tools = await client.runs.query(project_ids=[project_id], trace_id=str(run.id), run_type="tool", selects=["NAME", "OUTPUTS"])
        context = "\n\n".join(str((tool.outputs or {}).get("output", {}).get("content")) for tool in tools.items)
        helpful, grounded = await asyncio.gather(
            (judges["helpfulness"] if rule else helpfulness_without_rule)(inputs=question, outputs=answer),
            judges["groundedness"](context=context, outputs=answer),
        )
        if rule:  # 규칙을 뺀 채점은 견줘 보려는 것이다 → 피드백으로 남기지 않는다
            for result in (helpful, grounded):
                client.create_feedback(run.id, key=result["key"], score=float(result["score"]), comment=result["comment"], session_id=project_id)
        return {r["key"]: float(r["score"]) for r in (helpful, grounded)}, {(run.id, r["key"]): r["comment"] for r in (helpful, grounded)}


def rounds(runs: list) -> list[list]:
    """같은 질문을 여러 번 보냈으면 판으로 나눈다 — 질문마다 첫 번째로 들어온 것끼리, 두 번째로 들어온 것끼리."""
    seen, result = {}, []
    for run in sorted(runs, key=lambda run: run.start_time):
        question = run.inputs["messages"][-1]["content"]
        seen[question] = seen.get(question, 0) + 1
        if seen[question] > len(result):
            result.append([])
        result[seen[question] - 1].append(run)
    return result


async def main(args: argparse.Namespace) -> None:
    client = Client()
    project_id = str(client.read_project(project_name=get_tracer_project()).id)
    runs = await recent_chat_runs(client, project_id, args.minutes)

    done = [run for run in runs if run.status == "success"]
    # 캐시에서 나온 답은 건너뛴다 — 그 요청은 검색을 하지 않았다. 근거가 트레이스에 없어서 채점할 수 없다
    cached = [run for run in done if run.outputs.get("cached")]
    gradable = [run for run in done if not run.outputs.get("cached")]
    scores = {run.id: {key: stats.avg for key, stats in (run.feedback_stats or {}).items() if key in KEYS} for run in gradable}
    new = gradable if args.no_rule else [run for run in gradable if len(scores[run.id]) < len(KEYS)]
    slots = asyncio.Semaphore(6)
    reasons = {}  # (런, 기준) → 채점기가 적은 이유
    for run, (result, why) in zip(new, await asyncio.gather(*(grade(client, project_id, run, slots, not args.no_rule) for run in new)), strict=True):
        scores[run.id] = result
        reasons |= why

    def passed_both(run) -> bool:
        return all(scores[run.id][key] == 1 for key in KEYS)

    print(f"최근 {args.minutes}분 · chat 런 {len(runs)}개 → 채점 {len(gradable)}개 (이번에 새로 {len(new)}개) · 캐시에서 나온 답 {len(cached)}개는 건너뜀")
    print(f"{'지시문':<12}{'채점':>4}  {'helpfulness':>11}  {'groundedness':>12}  {'둘 다 통과':>12}   판마다")
    # 어느 지시문이 답했는지는 서버가 트레이스에 적어 둔다(routers/chat.py). 적혀 있지 않은 런은 그 전에 들어온 요청이다 → default
    names = sorted({(run.metadata or {}).get("prompt", "default") for run in gradable})
    for name in names:
        mine = [run for run in gradable if (run.metadata or {}).get("prompt", "default") == name]
        passed = {key: sum(scores[run.id][key] == 1 for run in mine) for key in KEYS}
        both = sum(passed_both(run) for run in mine)
        by_round = " · ".join(f"{sum(passed_both(run) for run in batch)}/{len(batch)}" for batch in rounds(mine))
        print(f"{name:<14}{len(mine):>4}  {passed['helpfulness']:>8}/{len(mine)}  {passed['groundedness']:>9}/{len(mine)}  {both:>7}/{len(mine)} ({both / len(mine):.0%})   {by_round}")

    if args.show:
        failed = [run for run in gradable if not passed_both(run)]
        earlier = [run.id for run in failed if (run.id, KEYS[0]) not in reasons]
        if earlier:  # 전에 채점한 런의 이유는 그때 남긴 피드백에서 읽는다
            # run.id는 문자열이고 피드백의 run_id는 UUID다 → 문자열로 맞춰서 잇는다
            reasons |= {(str(f.run_id), f.key): f.comment for f in client.list_feedback(run_ids=earlier, feedback_key=KEYS)}
        for run in failed:
            keys = [key for key in KEYS if scores[run.id][key] != 1]
            answer = " ".join(convert_to_messages(run.outputs["messages"])[-1].text.split())
            print(f"\n❌ {' · '.join(keys)}  [{(run.metadata or {}).get('prompt', 'default')}]  {run.inputs['messages'][-1]['content']}\n   {answer[:160]}")
            for key in keys:
                print(f"   이유({key}): {' '.join((reasons.get((run.id, key)) or '').split())[:220]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=60, help="지금부터 몇 분 전까지의 요청을 볼지")
    parser.add_argument("--show", action="store_true", help="통과하지 못한 질문과 답을 보여 준다")
    parser.add_argument("--no-rule", action="store_true", help="이 서비스의 규칙을 모르는 채점기로 채점해 본다 (피드백으로 남기지 않는다)")
    asyncio.run(main(parser.parse_args()))
