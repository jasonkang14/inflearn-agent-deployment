"""7.3 (선택) — Batch API로 오프라인 대량 작업을 절반 단가에.

지연에 둔감한 작업(골든 데이터셋 답변 재생성, 9.2 재색인용 맥락 문장 생성 등)은 실시간 API 대신
Batch API로 보낸다: 표준 대비 **50% 단가**, 24시간 내 완료 보장(대개 수 분~수십 분).
수업 중 실시간 회수는 기대하지 말 것 — 제출(submit)은 이 회차에서, 회수(collect)는 다음 회차 시작에 한다.

    uv run python scripts/batch_job.py submit          # JSONL 생성 → 업로드 → 배치 생성 (id는 data/batch/batch_id.txt)
    uv run python scripts/batch_job.py check [id]      # 상태 확인
    uv run python scripts/batch_job.py collect [id]    # 결과 회수 + 동기 대비 비용 비교
"""

import argparse
import json
import sys

import pandas as pd
from dotenv import load_dotenv

from app.config import ROOT, get_settings

load_dotenv(ROOT / ".env")

from openai import OpenAI  # noqa: E402

from app.pricing import PRICE  # noqa: E402

BATCH_DIR = ROOT / "data" / "batch"
INPUT, OUTPUT, ID_FILE = BATCH_DIR / "input.jsonl", BATCH_DIR / "output.jsonl", BATCH_DIR / "batch_id.txt"
GOLDEN = ROOT / "datasets" / "sampled_golden_dataset.csv"


def build_input(model: str) -> int:
    """골든 14문항의 답변을 mini로 재생성하는 요청 묶음 — custom_id로 결과를 되찾는다 (순서 비보장)."""
    golden = pd.read_csv(GOLDEN)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with open(INPUT, "w", encoding="utf-8") as f:
        for i, row in golden.iterrows():
            f.write(
                json.dumps(
                    {
                        "custom_id": f"q-{i}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": model,
                            "max_tokens": 256,
                            "messages": [
                                {"role": "user", "content": f"다음 사내 규정 질문에 한국어로 간결히 답하세요: {row['question']}"}
                            ],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(golden)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["submit", "check", "collect"])
    ap.add_argument("batch_id", nargs="?")
    args = ap.parse_args()
    settings = get_settings()
    client = OpenAI()
    model = settings.small_llm_model

    if args.action == "submit":
        n = build_input(model)
        with open(INPUT, "rb") as fh:
            uploaded = client.files.create(file=fh, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h"
        )
        ID_FILE.write_text(batch.id)
        print(json.dumps({"batch_id": batch.id, "requests": n, "status": batch.status, "completion_window": "24h",
                          "next": "uv run python scripts/batch_job.py check"}, ensure_ascii=False))
        return 0

    if not args.batch_id and not ID_FILE.exists():
        print(f"batch_id가 없습니다 — 먼저 submit 하거나 id를 인자로 주세요 ({ID_FILE} 없음)")
        return 2
    bid = args.batch_id or ID_FILE.read_text().strip()
    batch = client.batches.retrieve(bid)
    counts = batch.request_counts
    print(json.dumps({"batch_id": bid, "status": batch.status,
                      "completed": getattr(counts, "completed", None), "failed": getattr(counts, "failed", None),
                      "total": getattr(counts, "total", None)}, ensure_ascii=False))
    if args.action == "check" or batch.status != "completed":
        return 0 if batch.status == "completed" else (2 if batch.status in ("failed", "expired", "cancelled") else 1)  # 2 = 기다려도 안 끝난다

    if not batch.output_file_id:  # 전부 실패하면 결과 파일 없이 오류 파일만 남는다
        print(json.dumps({"error": "output_file 없음 — 전부 실패", "error_file_id": batch.error_file_id}, ensure_ascii=False))
        return 1
    content = client.files.content(batch.output_file_id).text
    OUTPUT.write_text(content, encoding="utf-8")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    inp = out = 0
    answers = {}
    for r in rows:
        if (r.get("response") or {}).get("status_code") != 200:  # 출력 파일엔 보통 성공만 — 실행 중 실패는 오류 파일(error_file_id)로 간다
            continue
        body = r["response"]["body"]
        inp += body["usage"]["prompt_tokens"]
        out += body["usage"]["completion_tokens"]
        answers[r["custom_id"]] = body["choices"][0]["message"]["content"]
    price = next((PRICE[k] for k in sorted(PRICE, key=len, reverse=True) if model.startswith(k)), None)  # pricing.cost_usd와 같은 prefix 규칙 · 없으면 비용은 비운다
    sync_cost = inp * price[0] + out * price[1] if price else None
    print(json.dumps({"results": len(answers), "failed": getattr(counts, "failed", None), "error_file_id": batch.error_file_id, "input_tokens": inp, "output_tokens": out,
                      "sync_cost_usd": round(sync_cost, 5) if price else None,
                      "batch_cost_usd(50%)": round(sync_cost / 2, 5) if price else None,
                      "output_file": str(OUTPUT)}, ensure_ascii=False))
    first = next(iter(answers.items()), None)
    if first:
        print(f"예시 {first[0]}: {first[1][:80]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
