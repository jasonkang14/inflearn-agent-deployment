"""서비스 설정 — 코드 상수를 환경 변수로 빼낸다 (2.1).

노트북에서는 모델명·경로가 코드에 박혀 있어도 됐지만, 서비스는 배포 환경
(로컬 / 컨테이너 / 스테이징)마다 값이 달라진다. 12-factor 원칙대로 설정을
환경 변수 하나로 모은다.

- 모든 경로는 저장소 루트 기준 절대경로 → CWD가 어디든 같은 벡터DB를 연다.
- `.env`는 여기서 읽지 않는다 — 진입점(app/main.py의 load_dotenv · compose의 env_file)이 os.environ에 올린다.
- import 시 아무것도 만들지 않는다. `get_settings()`를 호출할 때 os.environ을 읽는다.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # 값의 출처는 os.environ 하나 — OpenAI·LangSmith SDK가 키를 읽는 곳과 같다. (env_file을 쓰면 .env 값이
    # Settings에만 들어가고 os.environ에는 안 올라간다 → 결국 load_dotenv를 따로 불러 .env를 두 번 읽게 된다)
    # 환경 변수 이름은 대소문자를 가리지 않는다: LLM_MODEL=gpt-4.1-mini → llm_model

    # --- 모델 ---
    llm_model: str = "gpt-4.1"
    small_llm_model: str = "gpt-4.1-mini"  # 7.2 라우팅용 (10.1 폴백 모델로도 쓴다)
    embedding_model: str = "text-embedding-3-large"
    max_tokens: int = 4096

    # --- 벡터 스토어 ---
    chroma_collection: str = "inhouse-collection"
    # 제공 자산(이전 강의에서 만든 컬렉션)은 읽기 전용 시드로 둔다.
    chroma_seed_dir: str = str(ROOT / "inhouse_collection")
    # Chroma는 열기만 해도 sqlite/HNSW 파일을 수정한다 → 런타임 복사본을 쓴다 (git이 더러워지지 않게)
    chroma_persist_dir: str = str(ROOT / "data" / "chroma")
    # 5.1/5.2 벡터DB 전략: CHROMA_HOST 가 없으면 로컬 persist 디렉토리, 있으면 Chroma 서버(HttpClient)
    chroma_host: str | None = None
    chroma_port: int = 8001  # 호스트에서 접속하는 포트(compose가 8001→8000 공개). 컨테이너 안에서는 8000

    # --- 세션 (3장): memory | postgres ---
    checkpointer: Literal["memory", "postgres"] = "memory"  # 3.1 InMemorySaver (재시작하면 증발) · 3.2 postgres — 오타면 기동 시 에러
    database_url: str = "postgresql://postgres:postgres@localhost:5432/agent"  # 3.2
    db_pool_size: int = 10  # 3.2 커넥션 풀 크기 (워커당)

    # --- 최적화 스위치 (Part 2) — 같은 이미지를 플래그만 바꿔 켜고 끄며 스코어보드로 비교한다 ---
    # 7.1 프롬프트 캐싱: 안정 프리픽스(프라이머)를 1,024 토큰 위로 + 히스토리 트리밍 방식
    cache_primer: bool = False
    trim_mode: Literal["off", "keep_prefix", "naive"] = "keep_prefix"
    history_turns: int = 3  # 모델에 보내는 최근 대화 턴 수 (트리밍 창)
    # 7.2 모델 라우팅: 난이도 분류 → simple은 mini 에이전트, complex는 gpt-4.1 에이전트
    routing: bool = False
    # 8.1 시맨틱 캐시: off | memory(워커별 — 고장 재현) | redis(공유)
    semantic_cache: Literal["off", "memory", "redis"] = "off"
    semantic_cache_threshold: float = 0.85
    redis_url: str = "redis://localhost:6379/0"
    # 9.1 하이브리드 검색 (source별 BM25 + dense 앙상블)
    hybrid_search: bool = False
    # 10.1 신뢰성: 재시도·폴백 / 장애 주입(수업용, 예: "rate_limit:0.5")
    fallbacks: bool = False
    retry_attempts: int = 2  # 지수 백오프 0.5s·1s (+지터) 뒤 폴백 — 모델 노드마다 반복되므로 크게 잡으면 요청이 길어진다
    fault_inject: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
