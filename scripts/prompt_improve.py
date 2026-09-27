"""9.4 — 온라인 평가 → 프롬프트 자동 개선 루프.

6.1에서 붙인 LangSmith 트레이스에서 **실서비스 요청**(run_name="chat")을 가져와 골든과 교집합을 채점하고,
실패 사례를 메타프롬프트에 넣어 개선안을 만든 뒤 **재평가해서 더 좋을 때만 채택**한다.
(수집원만 실서비스 트레이스로 바뀐 것이고, 개선 루프 자체는 이전 강의의 노트북과 같다)

⚠️ 이름 필터(`eq(name, "chat")`)가 없으면 채점기·재색인 등 다른 런이 최근 목록을 채워 질문이 거의 안 모인다(실측: 최근 40개 중 chat 1개) —
   6.1의 산출물(run_name)이 9.4의 입력이 되는 구조다.

    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/prompt_improve.py [--limit 40] [--dry-run] [--apply]
      --dry-run : 트레이스 수집·매칭까지만 (비용 0)
      --apply   : 채택되면 prompts/system_v2.txt 로 저장 (배포는 프롬프트 교체 + 재기동 — 사람이 검토한 뒤)
    평가는 서비스와 같은 플래그로: 서비스가 CACHE_PRIMER=true면 여기도 true로 — 후보에도 같은 프라이머가 붙는다(app/agent.py).
"""

import argparse
import asyncio
import json
import os
import sys
import warnings

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.config import ROOT, get_settings

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langsmith import Client  # noqa: E402

from app.agent import SYSTEM_PROMPT, create_inhouse_agent  # noqa: E402

GOLDEN = ROOT / "datasets" / "sampled_golden_dataset.csv"


class Grade(BaseModel):
    correctness: int = Field(description="정답이면 1, 아니면 0")
    reasoning: str = ""


JUDGE = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a teacher grading a quiz. Grade 1 if the student's answer contains the key facts of the reference answer, else 0."),
        ("user", "Question: {question}\nReference answer: {reference}\nStudent answer: {answer}"),
    ]
)
META = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """너는 사내 문서 QnA 에이전트의 시스템 프롬프트를 고치는 엔지니어다.
아래 현재 프롬프트와 실패 사례를 보고 **개선된 시스템 프롬프트 전문만** 출력한다(설명·머리말 금지).
도구 사용 절차(check_faq → get_document_name → retriever_tool)는 유지하고, 실패의 원인을 정확히 겨냥한 지시를 추가한다.""",
        ),
        ("user", "현재 시스템 프롬프트:\n---\n{prompt}\n---\n\n실패 사례:\n{failures}\n\n개선된 시스템 프롬프트:"),
    ]
)


async def evaluate(prompt: str, df: pd.DataFrame, settings, judge, label: str) -> tuple[float, list[dict]]:
    agent = create_inhouse_agent(settings, system_prompt=prompt)
    ok, fails = 0, []
    for _, r in df.iterrows():
        res = await agent.ainvoke({"messages": [HumanMessage(content=r["question"])]}, {"run_name": "eval"})  # 서비스 런(chat)과 구분
        answer = res["messages"][-1].content
        g = await judge.ainvoke({"question": r["question"], "reference": r["answer"], "answer": answer}, {"run_name": "eval-judge"})
        if g.correctness:
            ok += 1
        else:
            fails.append({"question": r["question"], "answer": answer, "reference": r["answer"], "why": g.reasoning})
    acc = ok / len(df)
    print(f"  [{label}] 정확도 {acc:.3f} ({ok}/{len(df)}) · 실패 {len(fails)}건")
    return acc, fails


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40, help="LangSmith에서 가져올 최근 서비스 요청 수")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--offline", action="store_true", help="트레이스에 골든 문항이 없을 때 골든 전체로 평가 (온라인 평가가 아님을 알고 쓸 때)")
    args = ap.parse_args()
    settings = get_settings()

    # 1) 실서비스 트레이스에서 최근 질문 수집 (6.1의 산출물) — 서비스 요청(name=chat)만
    client = Client()
    project = os.environ.get("LANGSMITH_PROJECT", "default")
    runs = list(client.list_runs(project_name=project, is_root=True, limit=args.limit, filter='eq(name, "chat")'))
    questions: list[str] = []
    for r in runs:
        msgs = (r.inputs or {}).get("messages") or []
        if msgs and isinstance(msgs[0], dict) and msgs[0].get("content"):
            questions.append(msgs[0]["content"])
    print(f"LangSmith 프로젝트 {project!r}: 서비스 런(name=chat) {len(runs)}개 → 질문 {len(questions)}건 수집")
    print(f"  최근 질문 예: {questions[:3]}")

    # 2) 정답이 있어야 채점할 수 있다 → 골든과 교집합
    golden = pd.read_csv(GOLDEN)
    df = golden[golden["question"].isin(set(questions))]
    if df.empty:  # 조용히 골든 전체로 바꾸면 '실서비스 실패로 개선'이라는 이 루프의 전제가 사라진다 → 명시할 때만
        if not args.offline:
            print("트레이스에 골든 문항이 없습니다 — 서비스에 골든 질문이 들어온 뒤 다시, 또는 골든 전체로 평가하려면 --offline")
            return 2
        print("--offline: 골든 전체로 평가합니다 (실서비스 트레이스와 무관).")
        df = golden
    print(f"채점 대상 {len(df)}문항 (실서비스에 들어온 질문 ∩ 골든)")
    if args.dry_run:
        print(json.dumps({"runs": len(runs), "questions": len(questions), "gradable": len(df), "dry_run": True}, ensure_ascii=False))
        return 0

    judge = JUDGE | ChatOpenAI(model="gpt-4.1", temperature=0).with_structured_output(Grade)
    print("현재 프롬프트 평가:")
    base_acc, fails = await evaluate(SYSTEM_PROMPT, df, settings, judge, "current")
    if not fails:
        print("실패 사례가 없어 개선 루프를 돌리지 않습니다 (이미 만점).")
        print(json.dumps({"base_accuracy": base_acc, "failures": 0, "adopted": False}, ensure_ascii=False))
        return 0

    # 3) 메타프롬프트로 개선안 생성 → 4) 재평가 → 5) 더 좋을 때만 채택
    meta = META | ChatOpenAI(model="gpt-4.1", max_tokens=1500, temperature=0)
    fail_text = "\n\n".join(
        f"- 질문: {f['question']}\n  에이전트 답: {f['answer'][:200]}\n  정답: {f['reference'][:200]}\n  채점 사유: {f['why']}"
        for f in fails[:3]
    )
    proposal = (await meta.ainvoke({"prompt": SYSTEM_PROMPT, "failures": fail_text}, {"run_name": "eval-meta"})).content.strip()
    print(f"\n개선안 생성 ({len(proposal)}자):\n---\n{proposal[:400]}…\n---\n")
    print("개선안 평가:")
    new_acc, new_fails = await evaluate(proposal, df, settings, judge, "proposed")
    adopted = new_acc > base_acc
    print(f"\n{'✅ 채택' if adopted else '❌ 기각'}: {base_acc:.3f} → {new_acc:.3f} (개선 루프는 측정이 지배한다)")
    if adopted and args.apply:
        (ROOT / "prompts" / "system_v2.txt").write_text(proposal, encoding="utf-8")
        print("prompts/system_v2.txt 저장 — 배포는 app/agent.py의 SYSTEM_PROMPT 교체 + 재기동")
    print(json.dumps({"evaluated": len(df), "base_accuracy": base_acc, "new_accuracy": new_acc,
                      "failures_before": len(fails), "failures_after": len(new_fails), "adopted": adopted}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
