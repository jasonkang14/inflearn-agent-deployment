"""세션 저장소 (3장) — 대화 기록이 어디에 사는가.

- 3.1 `memory`   : InMemorySaver. 프로세스 메모리에 산다 → 재시작하면 증발,
                   워커가 2개면 서로 다른 기억을 가진다.
- 3.2 `postgres` : 서버 밖(DB)에 산다 → 재시작·스케일아웃 생존.

lifespan에서 `async with build_checkpointer(settings) as checkpointer:`로 열고,
앱이 내려갈 때 함께 닫는다.
"""

from contextlib import asynccontextmanager

from app.config import Settings


@asynccontextmanager
async def build_checkpointer(settings: Settings):
    from langgraph.checkpoint.memory import InMemorySaver

    yield InMemorySaver()
