"""서비스 설정 — 코드 상수를 환경 변수로 빼낸다 (2.1).

노트북에서는 모델명·경로가 코드에 박혀 있어도 됐지만, 서비스는 배포 환경
(로컬 / 컨테이너 / 스테이징)마다 값이 달라진다. 12-factor 원칙대로 설정을
환경 변수 하나로 모은다.

- 모든 경로는 절대경로 → CWD가 어디든 같은 벡터DB를 연다.
- `.env`는 여기서 읽지 않는다 — 진입점(app/main.py의 load_dotenv · compose의 env_file)이 os.environ에 올린다.
- import 시 아무것도 만들지 않는다. `Settings()`를 만들 때 os.environ을 읽는다.
"""

from pathlib import Path

from pydantic_settings import BaseSettings

SERVICE_DIR = Path(__file__).resolve().parent.parent  # 이 서비스 폴더 (server/)
ROOT = SERVICE_DIR.parent  # 저장소 루트 — .env와 제공 자산(inhouse_collection)이 있는 곳


class Settings(BaseSettings):
    # 값의 출처는 os.environ 하나 — OpenAI·LangSmith SDK가 키를 읽는 곳과 같다. (env_file을 쓰면 .env 값이
    # Settings에만 들어가고 os.environ에는 안 올라간다 → 결국 load_dotenv를 따로 불러 .env를 두 번 읽게 된다)
    # 환경 변수 이름은 대소문자를 가리지 않는다: LLM_MODEL=gpt-5.4 → llm_model

    # --- 모델 ---
    llm_model: str = "gpt-5.4-mini"
    embedding_model: str = "text-embedding-3-large"

    # --- 벡터 스토어 ---
    chroma_collection: str = "inhouse-collection"
    # 제공 자산(이전 강의에서 만든 컬렉션)은 읽기 전용 시드로 둔다.
    chroma_seed_dir: str = str(ROOT / "inhouse_collection")
    # Chroma는 열기만 해도 sqlite/HNSW 파일을 수정한다 → 런타임 복사본을 쓴다 (git이 더러워지지 않게)
    chroma_persist_dir: str = str(SERVICE_DIR / "data" / "chroma")

    # --- CORS (2.2) ---
    # 이 API를 브라우저에서 부를 수 있는 오리진. 클라이언트(client/, Vite)가 :5173에서 뜬다.
    # 배포하면 프론트 도메인으로 바꾼다: CORS_ORIGINS='["https://qa.example.com"]'
    cors_origins: list[str] = ["http://localhost:5173"]

