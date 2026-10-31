# 🔌 2.1 FastAPI로 감싸기 — 노트북 에이전트에 주소를 달다

1.1의 에이전트를 FastAPI 서버로 띄운다. 서버는 에이전트 파일을 셀처럼 실행하지 않고 **import**한다 — 그래서 import 한 줄의 부작용을 먼저 보고, 설정·자원·조립을 떼어 낸 `app/`을 연다. 이 회차부터 노트북은 없다: 터미널 두 개(왼쪽 명령 · 오른쪽 서버)와 브라우저(LangSmith)만 쓴다.

## 🗂 이 폴더의 코드
| 파일 | 하는 일 | 1.1 표의 어느 줄 |
|---|---|---|
| `app/config.py` | `Settings` — 모델명·경로를 환경 변수에서. 경로는 절대경로 | 벡터DB 경로 |
| `app/retrieval.py` | 벡터DB 연결 — 부를 때 연다. 시드 대신 런타임 복사본(`data/chroma`) | import 부작용 |
| `app/agent.py` | `create_inhouse_agent(settings)` — 원본과 같은 도구·프롬프트를 함수 안에서 조립 | import 부작용 |
| `app/schemas.py` | `ChatRequest` · `ChatResponse` — 토큰은 LangChain `UsageMetadata`, 비용·지연 대신 `run_id` | — |
| `app/routers/chat.py` | `POST /chat` — 1.1과 같은 `agent.invoke(...)` | 쓰는 사람은 나 한 명 |
| `app/main.py` | `.env` → os.environ 한 번 · lifespan에서 조립 한 번 | 키는 `.env`에 |

## ⚙️ 시작 상태
- 저장소 루트에서 `git status`가 깨끗하다 (1.1 뒤라 `inhouse_collection`이 `M`이면 `git checkout -- inhouse_collection`)
- 이 폴더에 `data/`가 없다 (다시 찍을 때는 `rm -rf 2.1/data`)
- 셸에 키가 export돼 있지 않다 — `unset OPENAI_API_KEY` (있으면 `.env`를 치워도 import가 성공한다)

---

## 1️⃣ 고장 — 주소가 없고, import 한 줄에 부작용 셋

저장소 루트, 왼쪽 터미널.

```bash
curl -X POST localhost:8000/chat          # 연결 거부 — 문이 없다
```

**① 키가 없으면 import가 실패한다** — `.env`를 저장소 밖으로 치운다(바로 위 폴더에 두면 `load_dotenv`가 올라가며 다시 찾는다).

```bash
mv .env /tmp/lesson.env
uv run python -c "import agents.inhouse_agent"     # → openai.OpenAIError: Missing credentials …
mv /tmp/lesson.env .env
```

**② 다른 폴더에서는 조용히 틀린다** — 에러 없이 빈 DB를 새로 만든다.

```bash
(cd datasets && PYTHONPATH=.. uv run python -c "import agents.inhouse_agent as a; print(a.vector_store._collection.count())")   # → 0
ls datasets                                        # → inhouse_collection이 새로 생겼다 (csv 셋 옆에)
rm -rf datasets/inhouse_collection
```

**③ 루트에서는 맞지만, 읽기만 했는데 커밋된 파일이 바뀐다**

```bash
uv run python -c "import agents.inhouse_agent as a; print(a.vector_store._collection.count())"   # → 26
git status --short                                 # → M inhouse_collection/…/data_level0.bin · M inhouse_collection/chroma.sqlite3
git checkout -- inhouse_collection
```

원인 — import는 파일을 위에서부터 한 번 실행한다. `agents/inhouse_agent.py` 모듈 스코프에 설정·자원·조립이 섞여 있다.

| 행 | 코드 | import하는 순간 |
|---|---|---|
| 12 | `load_dotenv()` | `.env`를 실행한 폴더에서 위로 찾는다 — 없으면 조용히 넘어간다 |
| 19 | `llm = ChatOpenAI(...)` | 키가 없으면 여기서 실패 ① |
| 23~27 | `Chroma(persist_directory="./inhouse_collection")` | 실행한 폴더 기준 → 빈 DB ② · 열기만 해도 파일을 쓴다 ③ |
| 맨 아래 | `agent = create_agent(...)` | 조립까지 끝나 있다 — 언제 조립할지 고를 수 없다 |

## 2️⃣ 수리 — 설정 · 벡터DB 연결 · 팩토리

`app/config.py` → `app/retrieval.py` → `app/agent.py` 순서로 연다. 이 폴더에서:

```bash
cd 2.1
uv run python -c "from app.config import get_settings; s = get_settings(); print(s.llm_model); print(s.chroma_seed_dir); print(s.chroma_persist_dir)"
LLM_MODEL=gpt-5.4 uv run python -c "from app.config import get_settings; print(get_settings().llm_model)"   # → gpt-5.4 — 환경 변수가 이긴다
uv run python -c "import app.main, os; print('data', os.path.exists('data'))"                               # → data False — 진입점까지 import해도 아무것도 안 생긴다
```

## 3️⃣ 서버 — 기동할 때 한 번 조립, 요청마다는 호출만

`app/schemas.py` → `app/routers/chat.py` → `app/main.py`. 오른쪽 터미널(이 폴더):

```bash
uv run uvicorn app.main:app     # → Application startup complete.
```

왼쪽 터미널:

```bash
curl localhost:8000/healthz     # → {"status":"ok"}
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "국내 출장 시 1일 식비 기준은 얼마인가요?"}' | uv run python -m json.tool --no-ensure-ascii
git -C .. status --short        # → 시드는 그대로 (data/는 .gitignore)
```

응답: `answer` · `sources`(expense_management_guide) · `usage`(약 3,800토큰) · `model` · `run_id`. 비용·지연 칸은 없다 — **브라우저 LangSmith** 프로젝트 `inflearn-agent-deployment`의 Runs 맨 위(= 이 `run_id`) → Latency 약 8–10s · Cost 약 $0.0035. 코드 없이 `.env`의 `LANGSMITH_TRACING=true`만으로 남는다.

## 4️⃣ 실패 — FastAPI가 정해 둔 응답

```bash
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' -d '{}'                # 422 "Field required" loc ["body","message"] — LLM 비용 0
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' -d '{"message": ""}'   # 422 string_too_short
curl -s -X POST localhost:8000/chat -H 'content-type: text/plain' -d '식비 기준?'               # 422 JSON이 아님
curl -s localhost:8000/                                                                         # 404 {"detail":"Not Found"}
curl -s localhost:8000/chat                                                                     # 405 {"detail":"Method Not Allowed"}
```

## 5️⃣ 고친 것, 남은 것 (1.1 마지막 표)

| 1.1 노트북이 당연하게 여긴 것 | 2.1 |
|---|---|
| 키는 내 컴퓨터의 `.env`에 있다 | ✅ `.env`는 진입점 `app/main.py` 한 곳이 읽는다 — Settings·OpenAI·LangSmith는 os.environ만 본다 |
| 벡터DB는 `./inhouse_collection` | ✅ 절대경로 + 런타임 복사본 |
| import는 아무 일도 안 한다 | ✅ 조립은 lifespan에서 한 번 |
| 쓰는 사람은 나 한 명, 질문은 하나씩 | 주소는 생겼다. 그런데 `async def` 안의 동기 `invoke` — 둘이 동시에 부르면 줄을 선다 (2.3) |
| 질문마다 빈 대화에서 시작한다 | 그대로 (3.1) |
| 에러가 나면 셀을 다시 실행한다 | 잘못된 요청은 422·404·405, 처리 못 한 예외는 500 한 줄(트레이스백은 서버 로그) |

다음 회차: curl로 대화하는 사람은 없다 — 이 서버에 브라우저를 붙인다 (2.2).
