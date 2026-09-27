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
    if settings.checkpointer == "postgres":
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        # 커넥션 풀 "한 줄": 요청마다 접속을 새로 맺지 않는다. kwargs는 라이브러리(from_conn_string)가 자기 연결에 쓰는
        # 옵션과 같다 — autocommit은 필수(setup()의 CREATE INDEX CONCURRENTLY는 트랜잭션 안에서 못 돈다), 나머지 둘은 맞춤.
        pool = AsyncConnectionPool(
            conninfo=settings.database_url,
            max_size=settings.db_pool_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        await pool.open()
        try:
            saver = AsyncPostgresSaver(pool)
            await saver.setup()  # 최초 실행 시 checkpoint 테이블 생성 (멱등)
            yield saver
        finally:
            await pool.close()
        return

    from langgraph.checkpoint.memory import InMemorySaver

    yield InMemorySaver()
