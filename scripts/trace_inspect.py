"""6.1 — 요청 ID로 LangSmith 트레이스를 찾아 '누가 느렸는지' 지목한다.

    uv run python scripts/trace_inspect.py <request_id>
    uv run python scripts/trace_inspect.py --slowest     # 최근 루트 런 중 가장 느린 것

응답 헤더 X-Request-ID → 로그 한 줄 → 이 스크립트: 세 곳이 같은 ID로 묶인다는 것이 6.1의 증명이다.
"""

import argparse
import os
import re
import sys
import warnings

from dotenv import load_dotenv

from app.config import ROOT

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from langsmith import Client  # noqa: E402


def dur(run) -> float:
    return (run.end_time - run.start_time).total_seconds() if run.end_time else -1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_id", nargs="?")
    ap.add_argument("--slowest", action="store_true", help="최근 루트 런 중 가장 느린 것")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    if args.request_id and not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", args.request_id):
        ap.error("request_id는 영숫자·._- 64자 이내(서버가 받는 형식) — LangSmith 필터 문자열에 그대로 들어간다")

    client = Client()
    project = os.environ.get("LANGSMITH_PROJECT", "default")

    if args.request_id:
        roots = list(
            client.list_runs(
                project_name=project, is_root=True, limit=args.limit,
                filter=f'has(metadata, \'{{"request_id": "{args.request_id}"}}\')',
            )
        )
        if not roots:
            print(f"request_id={args.request_id} 로 트레이스를 찾지 못했습니다 (프로젝트 {project}). 반영이 몇 초 늦을 수 있습니다.")
            return 1
        root = roots[0]
    else:
        # 서비스 요청(run_name="chat")만 — 채점기·재색인 같은 다른 런이 섞이지 않게 (9.4도 같은 규칙)
        roots = list(client.list_runs(project_name=project, is_root=True, limit=args.limit, filter='eq(name, "chat")'))
        if not roots:
            print("루트 런이 없습니다.")
            return 1
        root = max(roots, key=dur) if args.slowest else roots[0]

    meta = (root.extra or {}).get("metadata", {})
    print(f"프로젝트 {project}")
    print(f"루트 런  {root.name}  {dur(root):.2f}s  request_id={meta.get('request_id')}  session_id={str(meta.get('session_id'))[:8]}")
    if root.end_time is None:
        print("⚠️ 아직 도착 중인 트레이스입니다(끝 시각 없음) — 10초쯤 뒤 다시 실행하세요.")
    print(f"질문: {str((root.inputs or {}).get('messages', ''))[:90]}")

    children = [r for r in client.list_runs(project_name=project, trace_id=root.trace_id) if r.id != root.id]
    children.sort(key=dur, reverse=True)
    print(f"\n하위 런 {len(children)}개 — 느린 순:")
    print(f"{'초':>6}  {'%':>5}  {'유형':<10} 이름")
    total = dur(root) or 1.0
    for r in children[:12]:
        print(f"{dur(r):>6.2f}  {dur(r) / total * 100:>4.0f}%  {r.run_type:<10} {r.name}")
    if children:
        top = children[0]
        print(f"\n범인: {top.name} ({top.run_type}) — {dur(top):.2f}s / 전체 {total:.2f}s ({dur(top) / total * 100:.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
