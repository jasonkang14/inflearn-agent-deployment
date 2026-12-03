"""골든 정답을 시맨틱 캐시에 넣는다 (redis-cache).

저장소 루트에서, 스택을 띄워 둔 채로:
    uv run python scripts/seed_cache.py

요청은 캐시에 답을 넣지 않는다. 사람이 확인한 답만 들어간다. `datasets/service_golden.csv`의 정답은
사람이 쓴 것이라서, 👍를 기다리지 않고 서비스를 열기 전에 넣어 둘 수 있다. 같은 질문은 한 번만 넣는다.

⚠️ 넣은 채로 재면 서비스가 아니라 이 정답지를 채점한다. 그래서 스코어보드는 회마다 캐시를 비우고 시작한다.
⚠️ 문서가 바뀌면 정답도 낡는다. 골든 정답을 먼저 고치고 다시 넣는다.
"""

import csv
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from app.cache import build_cache
from app.config import Settings

GOLDEN = Path("datasets/service_golden.csv")  # 스코어보드와 같은 문항


def main() -> None:
    # 앱과 같은 함수로 열어서 같은 색인 · 같은 임베딩 모델을 쓴다. REDIS_URL의 기본값이 compose가 이 컴퓨터에 열어 둔 localhost:6379다
    cache = build_cache(Settings())
    with GOLDEN.open(encoding="utf-8") as f:
        rows = list({row["question"]: row for row in csv.DictReader(f)}.values())  # 다시 묻는 문항(같은 글자)은 한 번만
    for row in rows:
        cache.store(prompt=row["question"], response=row["answer"], metadata={"source": "golden"})  # source = 누가 확인했나
    print(f"{GOLDEN}의 정답 {len(rows)}개를 캐시에 넣었습니다.")


if __name__ == "__main__":
    main()
