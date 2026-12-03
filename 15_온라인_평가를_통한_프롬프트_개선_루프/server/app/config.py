"""서비스 설정 — 코드 상수를 환경 변수로 빼낸다 (fastapi-server).

노트북에서는 모델명·경로가 코드에 박혀 있어도 됐지만, 서비스는 배포 환경
(로컬 / 컨테이너 / 스테이징)마다 값이 달라진다. 12-factor 원칙대로 설정을
환경 변수 하나로 모은다.

- 모든 경로는 절대경로 → CWD가 어디든 같은 벡터DB를 연다.
- `.env`는 여기서 읽지 않는다 — 진입점(app/main.py의 load_dotenv · compose의 env_file)이 os.environ에 올린다.
- import 시 아무것도 만들지 않는다. `Settings()`를 만들 때 os.environ을 읽는다.
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings

SERVICE_DIR = Path(__file__).resolve().parent.parent  # 이 서비스 폴더 (server/)
ROOT = SERVICE_DIR.parent  # 저장소 루트 — .env가 있는 곳


class Settings(BaseSettings):
    # 값의 출처는 os.environ 하나 — OpenAI·LangSmith SDK가 키를 읽는 곳과 같다. (env_file을 쓰면 .env 값이
    # Settings에만 들어가고 os.environ에는 안 올라간다 → 결국 load_dotenv를 따로 불러 .env를 두 번 읽게 된다)
    # 환경 변수 이름은 대소문자를 가리지 않는다: LLM_MODEL=gpt-5.4 → llm_model

    # --- 모델 ---
    llm_model: str = "gpt-5.4"  # tracing-baseline 기준선부터 서비스는 gpt-5.4로 답한다 (notebook-demo 노트북은 gpt-5.4-mini)
    embedding_model: str = "text-embedding-3-large"

    # --- 벡터 스토어 ---
    chroma_collection: str = "inhouse-collection"
    # 벡터DB는 서비스 폴더 안에 두고 git에는 올리지 않는다(.gitignore) — 실제 서비스도 벡터DB를 저장소에 커밋하지 않는다.
    chroma_persist_dir: str = str(SERVICE_DIR / "inhouse_collection")
    # docker-compose: 지정하면 파일을 직접 열지 않고 Chroma 서버에 HTTP로 붙는다 (compose의 CHROMA_HOST=chroma)
    chroma_host: str | None = None
    chroma_port: int = 8000  # hybrid-search: 호스트에서 붙을 때는 compose가 열어 둔 8001

    # --- CORS (react-client) ---
    # 이 API를 브라우저에서 부를 수 있는 오리진. 클라이언트(client/, Vite)가 :5173에서 뜬다.
    # 배포하면 프론트 도메인으로 바꾼다: CORS_ORIGINS='["https://qa.example.com"]'
    cors_origins: list[str] = ["http://localhost:5173"]

    # --- 대화 기록 (conversation-memory) ---
    # 체크포인터가 대화를 저장하는 Postgres. 로컬은 README의 `docker run` 한 줄로 띄운 컨테이너(:5432, DB chat_history)
    database_url: str = "postgresql://postgres:postgres@localhost:5432/chat_history"

    # --- 프롬프트 캐싱 (prompt-caching) ---
    # 모델에 보내는 대화를 최근 몇 턴으로 줄일지. 저장된 대화는 그대로 두고 보내는 것만 줄인다
    history_turns: int = 3
    # 지시문 뒤에 고정 문서 목차(app/agent.py의 REFERENCE)를 붙일지. 
    reference_block: bool = True

    # --- 시맨틱 캐시 (redis-cache) ---
    semantic_cache: bool = False  # compose에서는 켠다. Redis 없이 uvicorn만 띄워도 서버가 뜨게 기본은 꺼 둔다
    redis_url: str = "redis://localhost:6379"
    # 질문 두 개의 임베딩 거리가 이 값 이하면 같은 질문으로 본다. 작을수록 엄격하다
    cache_distance: float = 0.30
    # 초(하루). 마지막으로 쓰인 뒤 이만큼 지나면 Redis가 지운다. redisvl은 캐시에 맞을 때마다 이 시간을 다시 채워서
    # 자주 묻는 질문의 답은 계속 남는다. 확인된 답만 들어 있으니 길게 둔다. 문서를 바꿨으면 기다리지 말고 캐시를 비운다
    cache_ttl: int = 86400
    # redis-cache: 켜면 캐시에서 찾은 답을 내주기 전에 작은 모델이 이 질문의 답으로 맞는지 한 번 더 본다 (app/cache_judge.py)
    # 판정이 걸러 주니까 cache_distance를 0.30쯤으로 넓혀서 같이 쓴다. 기본은 꺼 둔다
    cache_judge: bool = False
    cache_judge_model: str = "gpt-5.4-mini" 

    # --- 하이브리드 검색 (hybrid-search) ---
    # 켜면 문서를 먼저 고르지 않고, 문서 전체에서 키워드 검색(BM25)과 벡터 검색을 합쳐 찾는다
    hybrid_search: bool = False
    # 켜면 검색할 때마다 어떤 청크를 왜 골랐는지(거리 · BM25 · RRF) 로그에 남긴다. 거리를 보려고 한 번 더 찾으니 기본은 꺼 둔다
    retrieval_log: bool = False
    
    # --- Contextual Retrieval (contextual-retrieval) ---
    # scripts/contextual_reindex.py가 청크마다 맥락 한 줄을 쓸 때 부르는 작은 모델. model-routing의 라우터도 이 모델로 보낸다
    small_llm_model: str = "gpt-5.4-mini"
    # 리랭커: 하이브리드 후보(최대 8개)를 질문과 같이 다시 읽고 줄 세운 뒤 위의 4개만 쓴다 (app/rerank.py). HYBRID_SEARCH=true일 때만 쓴다
    # off · llm(작은 모델이 후보를 한 번에 읽고 점수) · cross-encoder(리랭커 전용 모델, CPU). 기본은 꺼 둔다
    rerank: Literal["off", "llm", "cross-encoder"] = "off"
    rerank_cache_dir: str | None = None  # cross-encoder 모델(약 570MB)을 받아 둘 폴더. compose는 볼륨에 둔다 — 비우면 임시 폴더

    # --- 모델 라우팅 (model-routing) ---
    # 켜면 요청마다 난이도를 분류해서, 쉬운 질문은 small_llm_model이 답한다
    routing: bool = False

    # --- 지시문 (online-eval) ---
    # 지정하면 server/app/prompts/ 안의 그 파일을 지시문으로 쓴다 (SYSTEM_PROMPT_FILE=v2.txt). 비워 두면 app/agent.py에 적힌 지시문이다
    system_prompt_file: str = ""
