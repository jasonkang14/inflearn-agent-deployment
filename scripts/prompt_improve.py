"""채점에서 떨어진 답을 모아 지시문 후보를 만들고, 같은 질문을 다시 보낸다 (online-eval).

저장소 루트에서, scripts/online_eval.py로 채점한 다음에:
    uv run python scripts/prompt_improve.py propose v2.txt   # 떨어진 답 → 후보 지시문 server/app/prompts/v2.txt
    uv run python scripts/prompt_improve.py replay           # 채점한 질문을 지금 떠 있는 서비스에 다시 보낸다

이 스크립트는 후보를 만들기만 한다. 후보가 더 나은지는 모른다 — 후보로 서비스를 띄우고(SYSTEM_PROMPT_FILE=v2.txt),
같은 질문을 다시 보내고(replay), 같은 채점기로 다시 채점해서(online_eval.py) 숫자로 정한다.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.messages import convert_to_messages
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.utils import get_tracer_project

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 후보를 쓰는 호출이 서비스 트레이스 사이에 섞이지 않게

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.agent import PROMPTS, REFERENCE, system_instructions
from app.config import Settings

# 같은 폴더의 채점 스크립트에서 가져온다 — 같은 런을, 같은 이름의 점수로 본다
from online_eval import KEYS, recent_chat_runs

URL = "http://localhost:8000/chat"
# 고치는 범위를 좁혀 둔다. 떨어진 질문을 지시문에 그대로 적으면 그 질문만 맞히는 지시문이 된다
REWRITE_RULES = """You maintain the system prompt of a question-answering agent for a company's internal documents.
You will get the current prompt and answers that failed a review, each with the reviewer's reason.
Rewrite the prompt so that these kinds of failures stop.
- Keep every existing instruction and every tool name exactly as it is.
- Add at most four short sentences. Write general rules; do not mention any specific question, topic or document.
- A fixed block is appended after the prompt and the agent reads it too. You cannot change it; do not repeat a rule it already states.
- Output only the full new prompt, with no explanation."""
# prompt-caching의 참고 블록(REFERENCE, 문서 목차)은 켜 두면 지시문 뒤에 그대로 붙는다 → 후보를 쓰는 모델에게 같이 보여 준다 (끄면 '없음')
REWRITE = ChatPromptTemplate.from_messages(
    [("system", REWRITE_RULES), ("human", "CURRENT PROMPT:\n{prompt}\n\nFIXED BLOCK APPENDED AFTER THE PROMPT:\n{reference}\n\nFAILED ANSWERS:\n{failures}")]
)


async def graded_runs(client: Client, project_id: str, minutes: int, prompt: str) -> list:
    """이 지시문으로 답했고 채점이 끝난 런."""
    runs = await recent_chat_runs(client, project_id, minutes)
    return [
        run
        for run in runs
        if (run.metadata or {}).get("prompt", "default") == prompt and all(key in (run.feedback_stats or {}) for key in KEYS)
    ]


async def propose(args: argparse.Namespace, client: Client, project_id: str, serving: str) -> int:
    runs = await graded_runs(client, project_id, args.minutes, serving)
    failed = [run for run in runs if any(run.feedback_stats[key].avg != 1 for key in KEYS)]
    if not failed:
        print(f"채점한 런 {len(runs)}개 가운데 떨어진 답이 없습니다. 먼저 scripts/online_eval.py를 돌리세요.")
        return 2
    # 채점기가 남긴 이유(피드백의 comment)를 같이 넘긴다 — 무엇이 문제였는지는 점수가 아니라 이유에 적혀 있다
    # run.id는 문자열이고 피드백의 run_id는 UUID다 → 문자열로 맞춰서 잇는다
    feedback = client.list_feedback(run_ids=[run.id for run in failed], feedback_key=KEYS)
    reasons = {(str(f.run_id), f.key): f.comment for f in feedback if f.score != 1}
    failures = "\n\n".join(
        f"QUESTION: {run.inputs['messages'][-1]['content']}\n"
        f"ANSWER: {convert_to_messages(run.outputs['messages'])[-1].text}\n"
        + "\n".join(f"REVIEW ({key}): {reason}" for (run_id, key), reason in reasons.items() if run_id == run.id)
        for run in failed
    )
    settings = Settings()
    current = system_instructions(settings)
    inputs = {"prompt": current, "reference": REFERENCE if settings.reference_block else "(none)", "failures": failures}
    candidate = (await (REWRITE | ChatOpenAI(model="gpt-5.4", temperature=1)).ainvoke(inputs)).text.strip()
    PROMPTS.mkdir(exist_ok=True)
    (PROMPTS / args.name).write_text(candidate + "\n", encoding="utf-8")
    added = [line for line in candidate.splitlines() if line not in current.splitlines()]
    print(f"지시문 {serving} · 채점한 런 {len(runs)}개 중 떨어진 답 {len(failed)}개 → 후보 server/app/prompts/{args.name}")
    print(f"지금 지시문 {len(current.splitlines())}줄 → 후보 {len(candidate.splitlines())}줄. 달라진 줄:")
    for line in added:
        print(f"  + {line}")
    return 0


async def replay(args: argparse.Namespace, client: Client, project_id: str) -> int:
    runs = await graded_runs(client, project_id, args.minutes, args.source)
    questions = sorted({run.inputs["messages"][-1]["content"] for run in runs})
    slots = asyncio.Semaphore(4)

    async def ask(http: httpx.AsyncClient, question: str) -> int:
        async with slots:
            return (await http.post(URL, json={"message": question})).status_code  # session_id 없이 = 질문마다 새 대화

    async with httpx.AsyncClient(timeout=120) as http:
        codes = [await asyncio.gather(*(ask(http, question) for question in questions)) for _ in range(args.times)]
    sent = sum(len(batch) for batch in codes)
    print(f"지시문 {args.source}로 채점한 질문 {len(questions)}개 × {args.times}번 = {sent}개를 보냈습니다 · 200 응답 {sum(code == 200 for batch in codes for code in batch)}개")
    return 0


async def main(args: argparse.Namespace) -> int:
    client = Client()
    project_id = str(client.read_project(project_name=get_tracer_project()).id)
    if args.command == "propose":
        return await propose(args, client, project_id, Settings().system_prompt_file or "default")
    return await replay(args, client, project_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("propose", help="떨어진 답을 모아 후보 지시문을 쓴다")
    p.add_argument("name", help="후보 파일 이름 (server/app/prompts/ 안에 쓴다. 예: v2.txt)")
    r = commands.add_parser("replay", help="채점한 질문을 지금 떠 있는 서비스에 다시 보낸다")
    r.add_argument("--source", default="default", help="어느 지시문으로 답한 질문을 다시 보낼지 (기본: default)")
    r.add_argument("--times", type=int, default=1, help="질문마다 몇 번 보낼지")
    for sub in (p, r):
        sub.add_argument("--minutes", type=int, default=60, help="지금부터 몇 분 전까지의 요청을 볼지")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
