"""자주 틀리는 질문을 찾고, 왜 틀리는지 AI에게 나눠 보게 해서 지시문 후보를 만들고, 그 질문들을 다시 물어 잰다 (online-eval).

저장소 루트에서:
    uv run python scripts/prompt_improve.py misses           # 스코어보드 근거(data/evidence)에서 자주 틀리는 질문
    uv run python scripts/prompt_improve.py propose v2.txt   # 왜 틀리는지 나눠 보고 → 후보 지시문 server/app/prompts/v2.txt
    uv run python scripts/prompt_improve.py replay           # 자주 틀리는 질문을 지금 떠 있는 서비스에 다시 묻고, 골든 채점기로 잰다

스코어보드는 강의마다 같은 골든 문항을 물었다 → 설정을 바꿔도 계속 틀리는 질문이 보인다. 그 질문들만 고친다.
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

import httpx
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.utils import get_tracer_project
from pydantic import BaseModel, Field

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "false"  # 진단 · 후보 · 채점 호출이 서비스 트레이스 사이에 섞이지 않게

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.agent import PROMPTS, REFERENCE, system_instructions
from app.config import Settings

# 틀린 질문을 찾아낸 스코어보드의 골든 파일과 채점기를 그대로 가져와서, 고쳐졌는지도 같은 기준으로 잰다
from scoreboard import GOLDEN, grade_chain

EVIDENCE = Path("data/evidence")  # scoreboard.py가 단계마다 문항별 결과를 남긴 곳
REPLAYS = Path("data/replays")  # replay 결과는 evidence와 따로 둔다. 섞이면 다시 물은 답 때문에 자주 틀리는 질문 목록이 바뀐다
URL = "http://localhost:8000/chat"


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
    propose와 replay가 둘 다 이 함수로 목록을 받으니까, 고친 질문과 다시 재는 질문이 늘 같다.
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
    print(f"\n🔁 = 답의 {args.min_rate:.0%} 이상을 틀린 질문 {len(chronic(args.min_rate))}개 — propose와 replay는 이 질문들만 본다 (--min-rate로 바꾼다)")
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
    후보가 더 나은지는 여기서 정하지 않는다. replay와 스코어보드로 재서 정한다.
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


async def prompt_names(client: Client, project_id: str, run_ids: list[str]) -> dict[str, str]:
    """replay한 답마다 어느 지시문이 답했는지 트레이스에서 읽어 온다.

    서버가 요청마다 지시문 이름을 트레이스 metadata의 prompt에 적어 둔다(routers/chat.py).
    사람이 이름을 붙이면 띄운 지시문과 다르게 적을 수 있어서, 서버가 적은 이름을 쓴다.
    트레이스가 LangSmith에 올라오기까지 몇 초 걸리니까, 다 보일 때까지 3초씩 최대 1분 기다린다.
    """
    for _ in range(20):
        pages = [await client.runs.query(project_ids=[project_id], ids=run_ids[i : i + 100], selects=["ID", "METADATA"]) for i in range(0, len(run_ids), 100)]
        names = {str(run.id): (run.metadata or {}).get("prompt", "default") for page in pages for run in page.items}
        if len(names) == len(run_ids):
            return names
        await asyncio.sleep(3)
    raise SystemExit(f"1분을 기다려도 트레이스 {len(run_ids) - len(names)}개가 LangSmith에 없습니다. 서비스의 LANGSMITH_TRACING을 확인하세요.")


def rounds(rows: list[dict]) -> list[list[dict]]:
    """한 지시문의 답을 판으로 나눈다. 질문마다 첫 번째 답끼리 한 판, 두 번째 답끼리 한 판이다.

    같은 지시문도 판마다 맞히는 수가 다르다. 판으로 나눠 봐야 두 지시문의 차이가 이 흔들림보다 큰지 보인다.
    """
    seen, result = defaultdict(int), []
    for row in rows:
        seen[row["question"]] += 1
        if seen[row["question"]] > len(result):
            result.append([])
        result[seen[row["question"]] - 1].append(row)
    return result


def show_replays(questions: list[dict]) -> None:
    """지금까지 replay한 지시문들을 열 하나씩 나란히 보여 준다.

    질문마다 맞힌 수, 합계, 판마다 맞힌 수를 찍는다.
    지금 자주 틀리는 질문 목록에 없는 줄과 에이전트가 쓰지 않은 답(캐시 · 실패한 요청)은 세지 않는다.
    """
    asked = {q["question"] for q in questions}
    results = {
        path.name.removesuffix(".jsonl"): [row for row in map(json.loads, path.open(encoding="utf-8")) if row["question"] in asked and answered(row)]
        for path in sorted(REPLAYS.glob("*.jsonl"))
    }
    width = max([8, *(len(name) + 2 for name in results)])
    print("\n" + "".join(f"{name:>{width}}" for name in results) + "   질문 (골든 채점기로 맞힌 수)")
    for q in questions:
        cells = [f"{sum(r['correct'] == 1 for r in rows if r['question'] == q['question'])}/{sum(r['question'] == q['question'] for r in rows)}" for rows in results.values()]
        print("".join(f"{cell:>{width}}" for cell in cells) + f"   {q['question']}")
    totals = [f"{sum(r['correct'] == 1 for r in rows)}/{len(rows)}" for rows in results.values()]
    print("".join(f"{cell:>{width}}" for cell in totals) + "   합계")
    for name, rows in results.items():
        print(f"판마다 {name}: " + " · ".join(f"{sum(r['correct'] == 1 for r in batch)}/{len(batch)}" for batch in rounds(rows)))


async def replay(args: argparse.Namespace, client: Client, project_id: str) -> int:
    """replay 명령: 자주 틀리는 질문을 지금 떠 있는 서비스에 다시 묻고, 골든 채점기로 채점해서 지시문별로 쌓는다.

    지금 지시문으로 한 번, 후보로 한 번 띄워서 돌리면 두 지시문이 같은 질문 · 같은 횟수 · 같은 채점기로 나란히 놓인다.
    채점기는 scoreboard.py와 같은 것이라, 틀렸다고 찾아낸 채점기로 고쳐졌는지도 잰다.
    결과는 data/replays/<지시문>.jsonl에 이어서 쌓으니까, 더 돌리면 판이 늘어난다.
    """
    questions = chronic(args.min_rate)
    if not questions:
        print(f"답의 {args.min_rate:.0%} 이상을 틀린 질문이 없습니다. misses로 먼저 보세요.")
        return 2
    slots = asyncio.Semaphore(4)

    async def ask(http: httpx.AsyncClient, q: dict) -> dict:
        """질문 하나를 묻고 골든 정답과 견줘 채점한다. 실패한 요청은 채점하지 않고 상태 코드만 남긴다."""
        async with slots:
            res = await http.post(URL, json={"message": q["question"]})  # session_id를 보내지 않아서 질문마다 새 대화다
        if res.status_code != 200:
            return {"question": q["question"], "error": res.status_code}
        body = res.json()
        grade = await grade_chain.ainvoke({"question": q["question"], "answer": body["answer"], "ground_truth": q["truth"]})
        return {"question": q["question"], "answer": body["answer"], "run_id": body["run_id"], "cached": body["cached"], "error": None, "correct": grade.correctness, "reasoning": grade.reasoning}

    async with httpx.AsyncClient(timeout=120) as http:
        rows = [row for _ in range(args.times) for row in await asyncio.gather(*(ask(http, q) for q in questions))]  # 한 판(질문 전부)씩 차례로 묻는다
    names = await prompt_names(client, project_id, [row["run_id"] for row in rows if not row["error"]])
    REPLAYS.mkdir(parents=True, exist_ok=True)
    for name in sorted(set(names.values())):
        with (REPLAYS / f"{name}.jsonl").open("a", encoding="utf-8") as f:  # 이어 쓰니까 더 물으면 판이 쌓인다
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows if not row["error"] and names[row["run_id"]] == name)

    print(f"자주 틀리는 질문 {len(questions)}개 × {args.times}번 = {len(rows)}개 · 답한 지시문: {', '.join(sorted(set(names.values())))}")
    if failed := sum(bool(row["error"]) for row in rows):
        print(f"⚠️ 실패한 요청 {failed}개 — 세지 않는다")
    if cached := sum(bool(row.get("cached")) for row in rows):
        print(f"⚠️ 캐시가 답한 {cached}개 — 세지 않는다. SEMANTIC_CACHE=false로 띄웠는지 확인하세요")
    show_replays(questions)
    return 0


async def main(args: argparse.Namespace) -> int:
    """하위 명령을 고른다. misses는 근거 파일만 읽으니까 LangSmith에 붙지 않는다."""
    if args.command == "misses":
        return show_misses(args)
    client = Client()
    project_id = str(client.read_project(project_name=get_tracer_project()).id)
    if args.command == "propose":
        return await propose(args, client, project_id)
    return await replay(args, client, project_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("misses", help="스코어보드 근거에서 자주 틀리는 질문을 본다")
    p = commands.add_parser("propose", help="자주 틀리는 질문이 왜 틀리는지 나눠 보고, 지시문 후보를 쓴다")
    p.add_argument("name", help="후보 파일 이름 (server/app/prompts/ 안에 쓴다. 예: v2.txt)")
    r = commands.add_parser("replay", help="자주 틀리는 질문을 지금 떠 있는 서비스에 다시 묻고, 골든 채점기로 잰다")
    r.add_argument("--times", type=int, default=5, help="질문마다 몇 번 물을지")
    for sub in (m, p, r):
        sub.add_argument("--min-rate", type=float, default=0.5, help="답의 이 비율 이상을 틀린 질문만 본다")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
