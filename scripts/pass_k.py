"""10.1 — pass^k: 같은 질문을 k번 물어 **매번** 정답인 비율 (일관성).

시맨틱 캐시가 켜져 있으면 2회차부터 같은 답이 돌아와 일관성이 공짜로 1.0이 된다 — 캐시의 부수효과이지 모델의 일관성이
아니다. 그래서 기본은 `X-Cache-Bypass: 1`로 캐시를 우회한다 (`--no-bypass`로 차이를 직접 보라: 동일 답변률이 1.0으로 뛴다).

    uv run python scripts/pass_k.py [k=2] [n=5] [--no-bypass]
"""

import argparse
import asyncio
import json
import sys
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


class Grade(BaseModel):
    correctness: int = Field(description="정답이면 1, 아니면 0")
    reasoning: str = ""


JUDGE = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a teacher grading a quiz. Grade 1 if the student's answer contains the key facts of the reference answer, else 0."),
        ("user", "Question: {question}\nReference answer: {reference}\nStudent answer: {answer}"),
    ]
)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int, default=2)
    ap.add_argument("n", nargs="?", type=int, default=5)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--no-bypass", action="store_true", help="캐시를 우회하지 않는다 (캐시가 일관성을 부풀리는 것을 보여줄 때)")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "datasets" / "sampled_golden_dataset.csv").head(args.n)
    judge = JUDGE | ChatOpenAI(model="gpt-4.1", temperature=0).with_structured_output(Grade)
    headers = {} if args.no_bypass else {"X-Cache-Bypass": "1"}

    rows = []
    async with httpx.AsyncClient(timeout=None) as c:
        for _, r in df.iterrows():
            oks, answers = [], []
            for _ in range(args.k):
                resp = (await c.post(f"{args.base}/chat", json={"message": r["question"]}, headers=headers)).json()
                ans = resp.get("answer", "")
                answers.append(ans)
                g = await judge.ainvoke({"question": r["question"], "reference": r["answer"], "answer": ans})
                oks.append(bool(g.correctness))
            rows.append({"all": all(oks), "any": any(oks), "identical": len(set(answers)) == 1})
            print(f"  {'✓' if all(oks) else '✗'} {['O' if o else 'X' for o in oks]} {'(동일 답변)' if rows[-1]['identical'] else '(답변 다름)'} :: {r['question'][:34]}")

    n = len(rows)
    print(json.dumps({"k": args.k, "n": n, "pass^k": round(sum(x["all"] for x in rows) / n, 3),
                      "pass@k": round(sum(x["any"] for x in rows) / n, 3),
                      "identical_text_rate": round(sum(x["identical"] for x in rows) / n, 3),
                      "cache_bypassed": not args.no_bypass}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
