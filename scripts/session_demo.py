"""3장 검증 — "기억 없는 API"와 세션의 차이를 4단계로 시연한다.

  [1] 세션 없이 두 번 묻기 → 기억상실      [2] 같은 session_id → 기억
  [3] 세션 두 개 → 서로 격리              [4] 서버 재시작 → (3.1) 증발 / (3.2) 생존

사용법:
    uv run python scripts/session_demo.py                       # 1~4단계 (scripts/server.sh restart 로 재시작)
    uv run python scripts/session_demo.py --no-restart          # 1~3단계만
    uv run python scripts/session_demo.py --restart-cmd "docker compose restart app"   # 5.2 이후
"""

import argparse
import os
import subprocess
import sys
import uuid

import httpx

BASE = os.environ.get("BASE_URL", "http://localhost:8000")  # 다른 포트면 BASE_URL=… (loadtest.py·hey.sh와 같은 방식)
NAME_Q = "내 이름이 뭐지?"


def chat(client: httpx.Client, message: str, session_id: str | None = None) -> dict:
    body: dict = {"message": message}
    if session_id:
        body["session_id"] = session_id
    res = client.post(f"{BASE}/chat", json=body)
    res.raise_for_status()
    return res.json()


def knows(answer: str, name: str) -> bool:
    return name in answer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--restart-cmd", default="scripts/server.sh restart")
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args()
    results: dict[str, bool] = {}

    with httpx.Client(timeout=None) as c:
        a1 = chat(c, "안녕, 내 이름은 철수야")
        a2 = chat(c, NAME_Q)
        results["1_no_session_amnesia"] = not knows(a2["answer"], "철수")
        print(f"[1] 세션 없음: '{NAME_Q}' → {a2['answer'][:60]!r}")
        print(f"    기억상실={results['1_no_session_amnesia']} (발급된 세션 {a1['session_id'][:8]} ≠ {a2['session_id'][:8]} — 요청마다 새 대화)")

        sid = str(uuid.uuid4())
        chat(c, "안녕, 내 이름은 영희야", sid)
        b2 = chat(c, NAME_Q, sid)
        results["2_session_remembers"] = knows(b2["answer"], "영희")
        print(f"[2] 같은 세션 {sid[:8]}: → {b2['answer'][:60]!r}  기억={results['2_session_remembers']}")

        sid_a, sid_b = str(uuid.uuid4()), str(uuid.uuid4())
        chat(c, "안녕, 내 이름은 민수야", sid_a)
        c3 = chat(c, NAME_Q, sid_b)
        results["3_isolated"] = not knows(c3["answer"], "민수")
        print(f"[3] 세션 격리: A({sid_a[:8]})='민수' 말함 → B({sid_b[:8]})에게 물음 → {c3['answer'][:60]!r}  격리={results['3_isolated']}")

        if not args.no_restart:
            print(f"[4] 서버 재시작: {args.restart_cmd}")
            subprocess.run(args.restart_cmd, shell=True, check=True, stdout=subprocess.DEVNULL)
            d = chat(c, NAME_Q, sid)
            results["4_survives_restart"] = knows(d["answer"], "영희")
            print(f"[4] 재시작 후 세션 {sid[:8]}: → {d['answer'][:60]!r}  대화 생존={results['4_survives_restart']}")

    print("RESULT", results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
