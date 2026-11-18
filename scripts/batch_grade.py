"""스코어보드의 채점을 Batch API로 다시 돌린다 (batch-api).

저장소 루트에서:
    uv run python scripts/batch_grade.py submit data/evidence/prompt-caching.jsonl      # 답들의 채점을 배치로 보낸다
    uv run python scripts/batch_grade.py check                                           # 끝났나 (0 끝남 · 1 아직 · 2 실패)
    uv run python scripts/batch_grade.py collect                                         # 결과를 받아 동기 채점과 비교한다

채점은 답이 나온 뒤에 하는 일이라 급하지 않다. Batch API는 24시간 안에 끝내 주는 대신 절반 값을 받는다.
채점기의 지시문과 답의 모양은 scoreboard.py 것을 그대로 가져온다 — 같은 채점기여야 판정을 나란히 놓을 수 있다.
"""

import csv
import json
import sys
from pathlib import Path

from openai import OpenAI
from scoreboard import (  # 같은 폴더의 scoreboard.py — import하면 .env도 같이 읽힌다
    GOLDEN,
    GRADER_INSTRUCTIONS,
    Grade,
)

MODEL = "gpt-5.4"  # scoreboard.py의 채점 모델과 같게 둔다 (temperature 1도 같다)
# 배치 호출은 LangSmith를 거치지 않는다 → 비용은 응답의 usage와 가격표로 직접 계산한다 (100만 토큰당 달러, 2026-11 가격표)
PRICE = {"input": 2.50, "output": 15.00}
BATCH_DISCOUNT = 0.5
STATE = Path("data/batch/batch.json")  # 제출한 배치의 id와 원본 파일 — check · collect가 읽는다


def submit(source: Path) -> int:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    with GOLDEN.open(encoding="utf-8") as f:
        truth = {ex["question"]: ex["answer"] for ex in csv.DictReader(f)}

    # 요청 하나가 한 줄. custom_id는 결과를 다시 짝지을 이름표다 — 결과 파일의 줄 순서는 보낸 순서와 다를 수 있다
    schema = Grade.model_json_schema() | {"additionalProperties": False}
    requests = [
        {
            "custom_id": f"q-{i}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": MODEL,
                "temperature": 1,
                "messages": [
                    {"role": "system", "content": GRADER_INSTRUCTIONS},
                    {"role": "user", "content": f"QUESTION: {row['question']}\nANSWER: {row['answer']}\nGROUND TRUTH: {truth[row['question']]}"},
                ],
                "response_format": {"type": "json_schema", "json_schema": {"name": "Grade", "strict": True, "schema": schema}},
            },
        }
        for i, row in enumerate(rows)
        if row["error"] is None and row["answer"]  # 답이 없는 문항은 채점할 게 없다 (scoreboard.py와 같은 규칙)
    ]
    STATE.parent.mkdir(parents=True, exist_ok=True)
    requests_file = STATE.with_name("requests.jsonl")
    requests_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests), encoding="utf-8")

    client = OpenAI()
    uploaded = client.files.create(file=requests_file.open("rb"), purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h")  # 고를 수 있는 값은 24h뿐이다
    STATE.write_text(json.dumps({"id": batch.id, "source": str(source)}), encoding="utf-8")
    print(f"{len(requests)}개 요청 → {requests_file}\n배치 {batch.id} · {batch.status}")
    return 0


def load_batch():
    if not STATE.exists():
        print("제출한 배치가 없습니다. 먼저 submit을 실행하세요.")
        raise SystemExit(2)
    state = json.loads(STATE.read_text(encoding="utf-8"))
    return (client := OpenAI()), state, client.batches.retrieve(state["id"])


def check() -> int:
    _, _, batch = load_batch()
    counts = batch.request_counts
    print(f"{batch.status} · 끝난 요청 {counts.completed}/{counts.total} · 실패 {counts.failed}")
    if batch.status == "completed":
        return 0
    return 1 if batch.status in ("validating", "in_progress", "finalizing") else 2  # 2: failed · expired · cancelled — 기다려도 안 끝난다


def collect() -> int:
    client, state, batch = load_batch()
    if batch.status != "completed":
        print(f"아직 {batch.status}입니다.")
        return 1

    rows = [json.loads(line) for line in Path(state["source"]).read_text(encoding="utf-8").splitlines()]
    grades, tokens = {}, {"input": 0, "output": 0}
    for line in client.files.content(batch.output_file_id).text.splitlines():
        result = json.loads(line)
        body = result["response"]["body"]
        grades[int(result["custom_id"].removeprefix("q-"))] = json.loads(body["choices"][0]["message"]["content"])["correctness"]
        tokens["input"] += body["usage"]["prompt_tokens"]
        tokens["output"] += body["usage"]["completion_tokens"]

    same = sum(rows[i]["correct"] == grade for i, grade in grades.items())
    sync_cost = sum(tokens[kind] * PRICE[kind] for kind in tokens) / 1_000_000
    print(f"{len(grades)}문항 · 배치 판정이 동기 판정과 같은 문항 {same}/{len(grades)}")
    for i, grade in sorted(grades.items()):
        if rows[i]["correct"] != grade:
            print(f"  갈린 문항: {rows[i]['question']} (동기 {rows[i]['correct']} · 배치 {grade})")
    print(f"정확도   동기 {sum(r['correct'] for r in rows) / len(rows):.4f} · 배치 {sum(grades.values()) / len(rows):.4f}")
    print(f"토큰     입력 {tokens['input']:,} · 출력 {tokens['output']:,}")
    print(f"비용     동기 가격 ${sync_cost:.6f} · 배치 가격 ${sync_cost * BATCH_DISCOUNT:.6f}")
    print(f"걸린 시간  제출부터 완료까지 {batch.completed_at - batch.created_at}초")
    if batch.error_file_id:  # 일부 요청만 실패하면 배치는 completed로 끝나고, 실패한 줄은 여기 따로 담긴다
        print(f"실패한 요청이 있습니다: {client.files.content(batch.error_file_id).text[:300]}")
    return 0


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["check"]
    raise SystemExit({"submit": lambda: submit(Path(args[0])), "check": check, "collect": collect}[command]())
