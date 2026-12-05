"""자주 틀리는 질문을 찾고, 왜 틀리는지 AI에게 나눠 보게 해서 지시문 후보를 만든다 (online-eval).

저장소 루트에서:
    uv run python scripts/prompt_improve.py misses           # 스코어보드 근거(data/evidence)에서 자주 틀리는 질문
    uv run python scripts/prompt_improve.py propose v2.txt   # 왜 틀리는지 나눠 보고 → 후보 지시문 server/app/prompts/v2.txt

스코어보드는 강의마다 같은 골든 문항을 물었다 → 설정을 바꿔도 계속 틀리는 질문이 보인다. 그 질문들만 고친다.
후보가 나은지는 후보로 띄워 스코어보드를 돌려서 잰다. 그 근거가 다음 misses에 더해진다.
"""

import argparse
import asyncio
import csv
import difflib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.utils import get_tracer_project
from pydantic import BaseModel, Field

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 진단 · 후보 호출이 서비스 트레이스 사이에 섞이지 않게

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.agent import PROMPTS, REFERENCE, system_instructions
from app.config import Settings

# 스코어보드가 물은 골든 파일 그대로 — 질문마다 정답을 여기서 읽는다
from scoreboard import GOLDEN

EVIDENCE = Path("data/evidence")  # scoreboard.py가 단계마다 문항별 결과를 남긴 곳


# AI가 자주 틀리는 질문 하나를 보고 내는 진단: 원인 하나와 패턴 한 문장.
# 원인을 셋으로 나눠야 지시문이 고칠 수 있는 질문(answer)만 골라낼 수 있다.
# docstring을 쓰면 스키마 설명으로 모델에 같이 가니까, 설명은 이 주석에만 적는다.
class Diagnosis(BaseModel):
    cause: Literal["answer", "retrieval", "grader"] = Field(
        description="answer: the facts the ground truth needs were in the retrieved passages, but the answer left them out or misused them. "
        "retrieval: those facts were not in the retrieved passages. "
        "grader: the answer agrees with the ground truth and the reviewer penalized something else."
    )
    pattern: str = Field(description="What the failing answers do wrong, as one short Korean sentence that would fit any question.")


# 진단을 맡은 AI의 지시문. 답은 Diagnosis 모양으로만 받는다(structured output)
DIAGNOSE_RULES = """You review a question that a question-answering agent over a company's internal documents keeps getting wrong.
You get the ground truth, several failing answers, each with the reviewer's reason and the passages the agent retrieved for it, and one passing answer when there is one.
Decide why the answers fail. Then write the pattern as one short Korean sentence that would fit any question: no topic, amounts or document names."""
DIAGNOSE = ChatPromptTemplate.from_messages(
    [
        ("system", DIAGNOSE_RULES),
        ("human", "QUESTION: {question}\nGROUND TRUTH: {truth}\n\n{failed}\n\nPASSING ANSWER: {passed}")
    ]
) | ChatOpenAI(model="gpt-5.4", temperature=1).with_structured_output(Diagnosis)

# 고치는 범위를 좁혀 둔다. 틀린 질문을 지시문에 그대로 적으면 그 질문만 맞히는 지시문이 된다
REWRITE_RULES = """You maintain the system prompt of a question-answering agent for a company's internal documents.
You will get the current prompt and failure patterns from questions the agent keeps getting wrong, each with one failing answer and the reviewer's reason.
Rewrite the prompt so that these kinds of failures stop.
- Keep every existing instruction and every tool name exactly as it is.
- Add at most four short sentences. Write general rules; do not mention any specific question, topic or document, and do not name kinds of questions either.
- A new rule must not contradict an existing instruction. In particular, do not make the agent add information the question did not ask for.
- A fixed block is appended after the prompt and the agent reads it too. You cannot change it; do not repeat a rule it already states.
- Output only the full new prompt, with no explanation."""
# prompt-caching의 참고 블록(REFERENCE, 문서 목차)을 켜 두면 지시문 뒤에 그대로 붙으니까, 후보를 쓰는 모델에게도 보여 준다(끄면 '없음')
REWRITE = ChatPromptTemplate.from_messages(
    [
        ("system", REWRITE_RULES),
        ("human", "CURRENT PROMPT:\n{prompt}\n\nFIXED BLOCK APPENDED AFTER THE PROMPT:\n{reference}\n\nFAILURE PATTERNS:\n{failures}")
    ]
)


def answered(row: dict) -> bool:
    """에이전트가 직접 쓴 답인지 본다.

    캐시가 돌려준 답이나 실패한 요청은 에이전트가 쓴 답이 아니라서, 틀린 횟수를 셀 때 넣지 않는다.
    """
    return not row.get("cached") and not row.get("error")


def misses() -> list[dict]:
    """스코어보드 근거를 질문별로 모아서, 질문마다 몇 번 틀렸는지 센다.

    강의마다 같은 골든 문항을 설정만 바꿔 물었으니, 한 질문이 여러 설정에서 여러 번 채점되어 있다.
    질문마다 정답 · 틀린 답 · 맞힌 답 · 틀린 파일 · 틀린 비율을 담아서, 틀린 비율이 높은 질문부터 돌려준다.
    """
    truth = {row["question"]: row["answer"] for row in csv.DictReader(GOLDEN.open(encoding="utf-8"))}
    found = defaultdict(lambda: {"failed": [], "passed": [], "stages": set()})
    # 최근 파일부터 읽어서, 진단할 때 트레이스(검색해 온 구절)가 아직 LangSmith에 남아 있는 런을 먼저 쓴다
    for path in sorted(EVIDENCE.glob("*.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True):
        for row in map(json.loads, path.open(encoding="utf-8")):
            if not answered(row) or row["question"] not in truth:  # 지금 골든에 없는 질문은 정답이 없어 다시 잴 수 없다
                continue
            q = found[row["question"]]
            q["passed" if row["correct"] == 1 else "failed"].append(row)
            if row["correct"] != 1:
                q["stages"].add(path.stem)
    questions = [{"question": question, "truth": truth[question], **q, "rate": len(q["failed"]) / (len(q["failed"]) + len(q["passed"]))} for question, q in found.items()]
    return sorted(questions, key=lambda q: -q["rate"])


def chronic(min_rate: float) -> list[dict]:
    """자주 틀리는 질문만 고른다. 이 루프가 고치려는 대상이다.

    답의 min_rate(기본 50%) 이상을 틀린 질문이다. 한두 번 틀린 질문은 우연일 수 있어서 뺀다.
    """
    return [q for q in misses() if q["rate"] >= min_rate]


def show_misses(args: argparse.Namespace) -> int:
    """misses 명령: 질문마다 몇 번 틀렸는지 표로 보여 주고, 자주 틀리는 질문에 🔁를 붙인다.

    근거 파일만 읽으니까 LLM도 LangSmith도 쓰지 않는다.
    """
    files = len(list(EVIDENCE.glob("*.jsonl")))
    questions = misses()
    if not questions:
        print(f"{EVIDENCE}에 스코어보드 근거가 없습니다. 먼저 scripts/scoreboard.py를 돌리세요.")
        return 2
    total = sum(len(q["failed"]) + len(q["passed"]) for q in questions)
    print(f"스코어보드 근거 {files}개 파일 · 질문 {len(questions)}개 · 에이전트가 쓴 답 {total}개 (캐시가 답한 줄 · 실패한 요청은 뺐다)")
    print(" 틀린 비율   틀림/답   틀린 파일  질문")  # 한글은 두 칸을 차지해서 숫자 칸에 맞춰 손으로 띄웠다
    for q in questions:
        if q["failed"]:
            mark = "🔁" if q["rate"] >= args.min_rate else "  "
            print(f"{mark}{q['rate']:>8.0%}  {len(q['failed']):>4}/{len(q['failed']) + len(q['passed']):<3}  {len(q['stages']):>6}/{files:<3}  {q['question']}")
    print(f"\n🔁 = 답의 {args.min_rate:.0%} 이상을 틀린 질문 {len(chronic(args.min_rate))}개 — propose는 이 질문들만 본다 (--min-rate로 바꾼다)")
    return 0


async def passages(client: Client, project_id: str, run_id: str) -> str:
    """그 답을 쓸 때 에이전트가 검색해 온 구절을 LangSmith 트레이스에서 읽어 온다.

    구절이 있었는데 답이 놓쳤는지, 구절이 아예 없었는지를 AI가 가리려면 이게 필요하다.
    구절은 같은 트레이스의 도구 런 출력에 있다. 보관 기간(14일)이 지나 트레이스가 없으면 "(트레이스 없음)"을 돌려준다.
    """
    tools = await client.runs.query(project_ids=[project_id], trace_id=run_id, run_type="tool", selects=["NAME", "OUTPUTS"])
    return "\n\n".join(str((tool.outputs or {}).get("output", {}).get("content")) for tool in tools.items) or "(트레이스 없음)"


async def diagnose(client: Client, project_id: str, q: dict) -> Diagnosis:
    """자주 틀리는 질문 하나를 AI(gpt-5.4)에게 보여 주고, 왜 틀리는지 진단을 받는다.

    틀린 답만 주면 원인은 짐작밖에 안 되니까 근거를 같이 준다.
    정답, 최근 틀린 답 셋(각각 채점 이유와 그때 검색해 온 구절), 같은 질문에 맞힌 답 하나다.
    """
    failed = q["failed"][:3]  # 최근 것 셋이면 패턴이 보인다. 다 넣으면 구절만 길어진다
    found = await asyncio.gather(*(passages(client, project_id, row["run_id"]) for row in failed))
    blocks = "\n\n".join(
        f"FAILING ANSWER {i}: {row['answer']}\nREVIEWER'S REASON: {row['reasoning']}\nPASSAGES RETRIEVED FOR THIS ANSWER:\n{text}"
        for i, (row, text) in enumerate(zip(failed, found, strict=True), 1)
    )
    passed = q["passed"][0]["answer"] if q["passed"] else "(none)"
    return await DIAGNOSE.ainvoke({"question": q["question"], "truth": q["truth"], "failed": blocks, "passed": passed})


async def propose(args: argparse.Namespace, client: Client, project_id: str) -> int:
    """propose 명령: 자주 틀리는 질문을 진단하고, 지시문으로 고칠 수 있는 것만 모아 후보 지시문을 쓴다.

    1. 질문마다 diagnose로 원인(answer · retrieval · grader)과 패턴을 받아서 보여 준다.
    2. answer만 남긴다.
    3. 지금 지시문과 남은 패턴들을 REWRITE에 넘겨 후보를 받고, server/app/prompts/<name>에 쓴다.
    4. 지금 지시문과 줄 단위로 견줘서 보여 준다. 그대로인 줄, 더한 줄(+), 뺀 줄(-)이다.
    후보가 더 나은지는 여기서 정하지 않는다. 후보로 띄워 스코어보드로 재서 정한다.
    """
    questions = chronic(args.min_rate)
    if not questions:
        print(f"답의 {args.min_rate:.0%} 이상을 틀린 질문이 없습니다. misses로 먼저 보세요.")
        return 2
    diagnoses = await asyncio.gather(*(diagnose(client, project_id, q) for q in questions))
    print(f"자주 틀리는 질문 {len(questions)}개 — 왜 틀리는지 (answer = 구절은 있었는데 답이 놓쳤다 · retrieval = 구절이 없었다 · grader = 채점기 탓)")
    for q, d in zip(questions, diagnoses, strict=True):
        print(f"  {d.cause:<9} {q['rate']:>4.0%}  {q['question']}\n            {d.pattern}")

    # 지시문이 고칠 수 있는 건 answer뿐이다. 구절이 없었으면(retrieval) 검색을, 채점기 탓이면(grader) 채점 기준을 고쳐야 한다
    fixable = [(q, d) for q, d in zip(questions, diagnoses, strict=True) if d.cause == "answer"]
    if not fixable:
        print("\n지시문으로 고칠 수 있는 질문(answer)이 없습니다. 후보를 쓰지 않습니다.")
        return 2
    failures = "\n\n".join(
        f"PATTERN: {d.pattern}\nQUESTION: {q['question']}\nFAILING ANSWER: {q['failed'][0]['answer']}\nREVIEW: {q['failed'][0]['reasoning']}" for q, d in fixable
    )
    settings = Settings()
    current = system_instructions(settings)
    # 서비스와 같은 설정으로 읽어야 같은 지시문이다. 셸과 컨테이너의 HYBRID_SEARCH가 다르면 엉뚱한 지시문을 고치게 된다
    base = settings.system_prompt_file or ("HYBRID_SYSTEM_PROMPT (HYBRID_SEARCH=true · 도구 search_documents)" if settings.hybrid_search else "SYSTEM_PROMPT (HYBRID_SEARCH=false · 도구 check_faq · get_document_name · retriever_tool)")
    print(f"\n고칠 지시문: {base}")
    inputs = {"prompt": current, "reference": REFERENCE if settings.reference_block else "(none)", "failures": failures}
    candidate = (await (REWRITE | ChatOpenAI(model="gpt-5.4", temperature=1)).ainvoke(inputs)).text.strip()
    PROMPTS.mkdir(exist_ok=True)
    (PROMPTS / args.name).write_text(candidate + "\n", encoding="utf-8")
    # 있던 줄은 그대로 둬야 하니까(REWRITE_RULES) - 줄이 보이면 후보를 쓴 모델이 규칙을 어긴 것이다
    lines = [line for line in difflib.ndiff(current.splitlines(), candidate.splitlines()) if not line.startswith("?")]  # ? 줄은 글자 단위 표시라 뺀다
    added, removed = sum(line.startswith("+") for line in lines), sum(line.startswith("-") for line in lines)
    print(f"\nanswer {len(fixable)}개의 패턴 → 후보 server/app/prompts/{args.name}")
    print(f"지금 지시문과 견주면 더한 줄 {added}개 · 뺀 줄 {removed}개 (줄 앞 + 더함 · - 뺌 · 빈칸 그대로)")
    for line in lines:
        print(f"  {line}")
    return 0


async def main(args: argparse.Namespace) -> int:
    """하위 명령을 고른다. misses는 근거 파일만 읽으니까 LangSmith에 붙지 않는다."""
    if args.command == "misses":
        return show_misses(args)
    client = Client()
    project_id = str(client.read_project(project_name=get_tracer_project()).id)
    return await propose(args, client, project_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("misses", help="스코어보드 근거에서 자주 틀리는 질문을 본다")
    p = commands.add_parser("propose", help="자주 틀리는 질문이 왜 틀리는지 나눠 보고, 지시문 후보를 쓴다")
    p.add_argument("name", help="후보 파일 이름 (server/app/prompts/ 안에 쓴다. 예: v2.txt)")
    for sub in (m, p):
        sub.add_argument("--min-rate", type=float, default=0.5, help="답의 이 비율 이상을 틀린 질문만 본다")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
