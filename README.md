# AI 에이전트 배포와 최적화 (노트북에서 실서비스까지)

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다. 회차마다 브랜치가 있고, 브랜치에는 그 회차까지의 코드만 있습니다. `main`은 가장 최근 회차와 같습니다.

| 브랜치 | 회차 |
|---|---|
| `1.1` | 1.1 노트북 데모 — 노트북에서만 도는 사내 문서 Q&A 에이전트 |
| `2.1` | 2.1 FastAPI로 감싸기 — 같은 에이전트를 `server/`의 API 서버로 |
| `2.2` | 2.2 클라이언트 붙이기 — CORS와 동시 요청 (`client/`의 React 앱 · `CORSMiddleware` · `await agent.ainvoke`) |
| `2.3` | 2.3 대화 기억 — 재시작해도 이어지는 세션 (`session_id` → `thread_id` · `AsyncPostgresSaver` · `GET /sessions/{id}/messages`) |
| `2.4` | 2.4 스트리밍과 진행 상황 — 만드는 대로 흘려보내기 (`POST /chat/stream` · FastAPI `EventSourceResponse` · 도구 진행 이벤트 · 끊긴 실행 이어서 끝내기) |
| `3.1` | 3.1 Dockerfile — uv 멀티스테이지, 비밀은 이미지 밖으로 (`Dockerfile` · `.dockerignore` · `GET /healthz`) |
| `3.2` | 3.2 docker-compose — app·PostgreSQL·Redis·Chroma를 명령 한 번에 (`docker-compose.yml` · `CHROMA_HOST`) |
| `3.3` | 3.3 트레이싱과 구조화 로깅 — 느린 요청의 범인 찾기 (`app/observability.py` · `run_id` · `scripts/trace_inspect.py`) |
| `3.4` | 3.4 서비스 베이스라인 — API 경계에서 재는 스코어보드 (`scripts/scoreboard.py` · `datasets/scoreboard.csv`) |
| `4.1` | 4.1 프롬프트 캐싱 — 캐시가 걸리는 프리픽스는 재 보고 끄고(gpt-5.4), 턴 경계 트리밍은 쓴다 (`REFERENCE` · `REFERENCE_BLOCK` · `keep_recent_turns` · `scripts/cache_check.py` · `datasets/conversation_golden.csv` · `scripts/conversation_scoreboard.py` · `--runs` · `scripts/show_scoreboard.py`) |

## 🚀 시작하기

```bash
uv sync                      # 의존성 설치
cp .env.sample .env          # OPENAI_API_KEY, LANGSMITH_API_KEY, LANGSMITH_PROJECT 입력
```

### 1.1 노트북

`1.1 데모와 서비스의 간극: 상태·동시성·장애·패키징.ipynb`를 열고 커널로 `.venv`를 고른 뒤 위에서부터 실행합니다.

### 2.1 서버

```bash
cp -R inhouse_collection server/   # 처음 한 번 — 서버가 여는 벡터DB (git에 올리지 않는다)
cd server
uv run uvicorn app.main:app        # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"message": "출장 식비 한도가 얼마인가요?"}'
```

### 2.3 대화 기록 저장소 (Postgres)

서버보다 먼저, Docker로 Postgres 하나를 띄웁니다 (대화 기록은 볼륨 `chat_history_pgdata`에 남습니다):

```bash
docker run -d --name chat-history-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=chat_history \
  -p 5432:5432 -v chat_history_pgdata:/var/lib/postgresql/data postgres:17-alpine
```

다음부터는 `docker start chat-history-postgres`로 다시 켭니다.

### 2.2 클라이언트

서버를 띄워 둔 채로 다른 터미널에서:

```bash
cd client
npm install
npm run dev                        # http://localhost:5173
```

### 3.1 이미지로 서버 띄우기

2.3의 Postgres를 띄워 둔 채로, 저장소 루트에서:

```bash
docker build -t inhouse-agent .
docker run -d --name inhouse-agent -p 8000:8000 --env-file .env \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/chat_history \
  -v "$PWD/server/inhouse_collection:/app/inhouse_collection" inhouse-agent
docker ps                          # (healthy)가 보이면 준비 완료
```

### 3.2 스택 전체 (compose)

```bash
cp -R inhouse_collection server/   # 처음 한 번 (2.1에서 했으면 생략)
docker compose up -d --build       # 코드를 고쳤으면 --build를 잊지 말 것
docker compose ps                  # app이 (healthy)면 준비 완료
docker compose down                # 대화 기록은 볼륨에 남는다 (down -v는 지운다)
```

### 3.3 느린 요청 찾기

```bash
docker compose logs app --no-log-prefix | jq -Rc 'fromjson? | select(.message == "request")'   # 요청마다 JSON 한 줄
uv run python scripts/trace_inspect.py <run_id>                                                # 그 요청의 시간이 어디로 갔나
```

### 3.4 스코어보드

스택을 띄워 둔 채로, 저장소 루트에서 (골든 40문항 + 부하 8개):

```bash
uv run python scripts/scoreboard.py "3.4 baseline" --note "compose, 워커 1"
```

### 4.1 프롬프트 캐시 확인

스택을 띄워 둔 채로, 저장소 루트에서:

```bash
uv run python scripts/cache_check.py             # 같은 질문을 새 대화로 3번 — 캐시에서 읽은 토큰과 비용
REFERENCE_BLOCK=true docker compose up -d        # 고정 참고 자료를 붙여 본다 (기본 꺼짐 — gpt-5.4에서는 캐시에서 읽히지 않았다)
uv run python scripts/cache_check.py --turns 9   # 한 대화에서 9턴
HISTORY_TURNS=100 docker compose up -d           # 대화를 자르지 않고 보내 본다 (기본 3턴)
```

### 4.1 대화 스코어보드

꼬리 질문이 이어지는 15턴 대화 하나를, 저장소 루트에서 자르지 않고 한 번, 최근 3턴으로 한 번:

```bash
HISTORY_TURNS=100 docker compose up -d --build --wait   # 사실상 자르지 않는다
uv run python scripts/conversation_scoreboard.py "4.1 대화 · 자르지 않음"
docker compose up -d --build --wait                     # 기본: 최근 3턴
uv run python scripts/conversation_scoreboard.py "4.1 대화 · 최근 3턴"
```

### 4.1 여러 번 재서 평균 내기 · 표로 보기

```bash
uv run python scripts/scoreboard.py "4.1 prompt caching" --runs 3   # 40문항을 세 번 — 평균을 한 줄로, 회마다의 정답 수는 note에
uv run python scripts/show_scoreboard.py                            # datasets/scoreboard.csv를 열 맞춘 표로 (맨 윗줄과의 차이 %)
uv run python scripts/show_scoreboard.py --base "3.3 baseline"      # 그 줄과 비교
```

답도 채점도 매번 조금씩 다르다. 한 문항 차이는 `--runs`로 여러 번 재 보고 말한다(시간과 돈은 N배).

## 📂 구조

```
1.1 데모와 서비스의 간극: 상태·동시성·장애·패키징.ipynb   # 1.1 노트북
agents/inhouse_agent.py      # 이전 강의의 에이전트 (노트북 셀 스타일)
documents/                   # 사내 문서 7종
datasets/sampled_golden_dataset.csv   # 1.1 노트북의 골든 14문항
datasets/service_golden.csv          # 스코어보드의 골든 40문항 — 34문항(위의 14 포함 · 문서 여러 개 · 조건 · 계산)을 대화 6개로 이어서 묻고, 끝에 6문항을 다른 사람이 다시 묻는다 (session 칸)
datasets/conversation_golden.csv      # 4.1 꼬리 질문이 이어지는 대화 15턴 (풀어 쓴 질문 · 정답 · 출처)
inhouse_collection/          # 사전 구축 Chroma 벡터DB (문서 7종 임베딩)
server/app/                  # 2.1 API 서버
  main.py                    # FastAPI 조립 — lifespan에서 에이전트를 한 번 만든다
  agent.py                   # create_inhouse_agent(settings)
  retrieval.py               # 벡터DB 연결
  config.py                  # 설정 (환경 변수) — 대화 기록 DB 주소 database_url (2.3)
  schemas.py · routers/chat.py   # POST /chat (session_id로 대화를 이어 간다) · POST /chat/stream (SSE) · GET /sessions/{id}/messages
  inhouse_agent.py           # 1.1 에이전트를 그대로 옮긴 것 (고장 장면용)
client/src/App.jsx           # 2.2 React 클라이언트 (Vite)
Dockerfile · .dockerignore   # 3.1 이미지
docker-compose.yml           # 3.2 app · Postgres · Chroma · Redis
server/app/observability.py  # 3.3 요청 로그 한 줄
scripts/trace_inspect.py     # 3.3 run_id 하나의 트레이스 쪼개 보기
scripts/scoreboard.py        # 3.4 골든 40문항을 API 경계에서 → datasets/scoreboard.csv
scripts/cache_check.py       # 4.1 요청의 앞부분을 캐시에서 읽었는지 — LangSmith에서 토큰을 읽는다
scripts/conversation_scoreboard.py  # 4.1 15턴을 한 대화로 보내 채점 → datasets/conversation_scoreboard.csv
scripts/show_scoreboard.py   # 4.1 스코어보드 csv를 열 맞춘 표로 — 기준 줄과의 차이 %
```
