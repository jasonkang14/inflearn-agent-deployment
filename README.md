# AI 에이전트 배포와 최적화 (노트북에서 실서비스까지)

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다. 회차마다 브랜치가 있고, 브랜치에는 그 회차까지의 코드만 있습니다. `main`에는 강의마다 폴더가 하나씩 있고, 폴더 안은 그 강의의 브랜치와 같습니다.

| 브랜치 | 회차 |
|---|---|
| `notebook-demo` | 데모와 서비스의 간극 — 노트북에서만 도는 사내 문서 Q&A 에이전트 |
| `fastapi-server` | FastAPI로 감싸기 — 같은 에이전트를 `server/`의 API 서버로 |
| `react-client` | 클라이언트 붙이기 — CORS와 동시 요청 (`client/`의 React 앱 · `CORSMiddleware` · `await agent.ainvoke`) |
| `conversation-memory` | 데이터베이스 연결하기 — 재시작해도 이어지는 세션 (`session_id` → `thread_id` · `AsyncPostgresSaver` · `GET /sessions/{id}/messages`) |
| `streaming` | 스트리밍과 진행 상황 — 만드는 대로 흘려보내기 (`POST /chat/stream` · FastAPI `EventSourceResponse` · 도구 진행 이벤트 · 끊긴 실행 이어서 끝내기) |
| `docker-image` | Dockerfile — uv 멀티스테이지, 비밀은 이미지 밖으로 (`Dockerfile` · `.dockerignore` · `GET /healthz`) |
| `docker-compose` | docker-compose — app·PostgreSQL·Redis·Chroma를 명령 한 번에 (`docker-compose.yml` · `CHROMA_HOST`) |
| `tracing-baseline` | 트레이싱과 구조화 로깅 그리고 최적화 baseline — 느린 요청의 범인 찾기, 그리고 API 경계에서 재는 스코어보드 (`app/observability.py` · `run_id` · `scripts/trace_inspect.py` · `scripts/scoreboard.py` · `datasets/scoreboard.csv`) |
| `prompt-caching` | 프롬프트 캐싱과 대화 이력 관리 — 모든 요청에 같은 문서 목차를 붙여 캐시가 걸리는 앞부분을 만들고, 긴 대화는 최근 몇 턴만 보낸다 (`REFERENCE` · `REFERENCE_BLOCK` · `keep_recent_turns` · `scripts/cache_check.py` · `datasets/conversation_golden.csv` · `scripts/conversation_scoreboard.py` · `--runs` · `scripts/show_scoreboard.py`) |
| `batch-api` | 저렴한 비용으로 최신 모델 사용 (Batch API) — 급하지 않은 채점을 절반 값으로 (`scripts/batch_grade.py`) |
| `redis-cache` | Redis를 활용한 캐싱 — 누가 맞다고 한 답만 캐시에 넣고, 그 질문은 모델을 부르지 않는다. 문턱은 재서 고른다. 찾은 답을 내줘도 되는지 작은 모델이 한 번 더 보는 것도 나란히 잰다 (`app/cache.py` · `routers/feedback.py` · `scripts/seed_cache.py` · `scripts/cache_sweep.py` · `CACHE_DISTANCE` · `app/cache_judge.py` · `CACHE_JUDGE` · `scripts/cache_sweep.py --judge`) |
| `hybrid-search` | 하이브리드 검색 — 검색기만 재는 스크립트, 문서 전체 하이브리드 검색은 재 보고 꺼 둔다 (`scripts/retrieval_eval.py` · `build_hybrid_retriever` · `HYBRID_SEARCH`) |
| `contextual-retrieval` | Contextual Retrieval을 통한 검색 효율 개선 — 청크 앞에 LLM이 쓴 맥락을 붙여 새 컬렉션에 색인하고, 원래 컬렉션과 견준다. 한 문항은 여러 번 물어서 가린다. RRF 뒤에 리랭커(작은 LLM · 전용 모델)를 붙여 볼 수 있다 — 재 보고 꺼 둔다 (`scripts/contextual_reindex.py` · `scripts/show_chunks.py` · `scripts/ask_repeat.py` · `CHROMA_COLLECTION` · `app/rerank.py` · `RERANK`) |
| `model-routing` | 쉬운 질문을 작은 모델로 routing — 비용은 내려가지만 어려운 문항 정확도도 내려가서 재 보고 끈다 (`app/routing.py` · `ROUTING` · `LLM_MODEL`) |
| `online-eval` | 온라인 평가를 통한 프롬프트 개선 루프 — 스코어보드 근거에서 설정을 바꿔도 계속 틀리는 질문을 찾고, AI가 왜 틀리는지 나눠 보고, 지시문으로 고칠 수 있는 것만 후보에 넣어, 그 질문들을 다시 물어 골든 채점기로 잰다 (`scripts/prompt_improve.py` · `SYSTEM_PROMPT_FILE`) |

## 🚀 시작하기

```bash
uv sync                      # 의존성 설치
cp .env.sample .env          # OPENAI_API_KEY, LANGSMITH_API_KEY, LANGSMITH_PROJECT 입력
```

### 노트북 (`notebook-demo`)

`1.1 데모와 서비스의 간극 - 상태·동시성·장애·패키징.ipynb`를 열고 커널로 `.venv`를 고른 뒤 위에서부터 실행합니다.

### 서버 (`fastapi-server`)

```bash
cp -R inhouse_collection server/   # 처음 한 번 — 서버가 여는 벡터DB (git에 올리지 않는다)
cd server
uv run uvicorn app.main:app        # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"message": "출장 식비 한도가 얼마인가요?"}'
```

### 대화 기록 저장소 (Postgres · `conversation-memory`)

서버보다 먼저, Docker로 Postgres 하나를 띄웁니다 (대화 기록은 볼륨 `chat_history_pgdata`에 남습니다):

```bash
docker run -d --name chat-history-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=chat_history \
  -p 5432:5432 -v chat_history_pgdata:/var/lib/postgresql/data postgres:17-alpine
```

다음부터는 `docker start chat-history-postgres`로 다시 켭니다.

### 클라이언트 (`react-client`)

서버를 띄워 둔 채로 다른 터미널에서:

```bash
cd client
npm install
npm run dev                        # http://localhost:5173
```

### 이미지로 서버 띄우기 (`docker-image`)

conversation-memory의 Postgres를 띄워 둔 채로, 저장소 루트에서:

```bash
docker build -t inhouse-agent .
docker run -d --name inhouse-agent -p 8000:8000 --env-file .env \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/chat_history \
  -v "$PWD/server/inhouse_collection:/app/inhouse_collection" inhouse-agent
docker ps                          # (healthy)가 보이면 준비 완료
```

### 스택 전체 (compose · `docker-compose`)

```bash
cp -R inhouse_collection server/   # 처음 한 번 (fastapi-server에서 했으면 생략)
docker compose up -d --build       # 코드를 고쳤으면 --build를 잊지 말 것
docker compose ps                  # app이 (healthy)면 준비 완료
docker compose down                # 대화 기록은 볼륨에 남는다 (down -v는 지운다)
```

### 느린 요청 찾기 (`tracing-baseline`)

```bash
docker compose logs app --no-log-prefix | jq -Rc 'fromjson? | select(.message == "request")'   # 요청마다 JSON 한 줄
uv run python scripts/trace_inspect.py <run_id>                                                # 그 요청의 시간이 어디로 갔나
```

### 스코어보드 (`tracing-baseline`)

스택을 띄워 둔 채로, 저장소 루트에서 (골든 40문항 + 부하 8개):

```bash
uv run python scripts/scoreboard.py tracing-baseline --note "compose, 워커 1"
```

### 프롬프트 캐시 확인 (`prompt-caching`)

스택을 띄워 둔 채로, 저장소 루트에서:

```bash
uv run python scripts/cache_check.py             # 같은 질문을 새 대화로 3번 — 캐시에서 읽은 토큰과 비용
REFERENCE_BLOCK=false docker compose up -d       # 고정 참고 자료를 빼고 띄운다 (기본 켜짐)
uv run python scripts/cache_check.py --turns 9   # 한 대화에서 9턴
HISTORY_TURNS=100 docker compose up -d           # 대화를 자르지 않고 보내 본다 (기본 3턴)
```

### 대화 스코어보드 (`prompt-caching`)

꼬리 질문이 이어지는 15턴 대화 하나를, 저장소 루트에서 자르지 않고 한 번, 최근 3턴으로 한 번:

```bash
HISTORY_TURNS=100 docker compose up -d --build --wait   # 사실상 자르지 않는다
uv run python scripts/conversation_scoreboard.py "prompt-caching 대화 · 자르지 않음"
docker compose up -d --build --wait                     # 기본: 최근 3턴
uv run python scripts/conversation_scoreboard.py "prompt-caching 대화 · 최근 3턴"
```

### 여러 번 재서 평균 내기 · 표로 보기 (`prompt-caching`)

```bash
uv run python scripts/scoreboard.py prompt-caching --runs 3   # 40문항을 세 번 — 평균을 한 줄로, 회마다의 정답 수는 note에
uv run python scripts/show_scoreboard.py                            # datasets/scoreboard.csv를 열 맞춘 표로 (맨 윗줄과의 차이 %)
uv run python scripts/show_scoreboard.py --base tracing-baseline      # 그 줄과 비교
```

답도 채점도 매번 조금씩 다르다. 한 문항 차이는 `--runs`로 여러 번 재 보고 말한다(시간과 돈은 N배).

### 채점을 배치로 (`batch-api`)

스코어보드를 한 번 돌린 뒤(문항별 답이 `data/evidence/`에 남는다):

```bash
uv run python scripts/batch_grade.py submit data/evidence/prompt-caching.jsonl      # 채점 요청을 배치로 보낸다
uv run python scripts/batch_grade.py check                                           # 끝났나 (0 끝남 · 1 아직 · 2 실패)
uv run python scripts/batch_grade.py collect                                         # 결과를 받아 동기 채점과 비교하고, 스코어보드에 '… batch' 줄을 더한다 (비용 = 배치 채점)
```

### 시맨틱 캐시 (`redis-cache`)

compose로 띄우면 켜져 있다. 대화의 첫 질문이 캐시에 있으면 응답의 `cached`가 `true`다.

요청은 캐시에 답을 넣지 않는다. 답이 들어가는 길은 둘이다.

- 화면의 첫 답 아래 👍 (`POST /feedback`). 캐시에서 나온 답에 👎를 누르면 그 항목이 지워진다.
- `scripts/seed_cache.py` — 골든 문항의 정답을 넣는다.

```bash
uv run python scripts/seed_cache.py              # 골든 정답 37개(같은 질문은 한 번)를 캐시에 넣는다
curl -s localhost:8000/feedback -H 'Content-Type: application/json' -d '{"session_id": "<응답의 session_id>", "helpful": true}'   # 👍
uv run python scripts/cache_sweep.py             # 문턱마다 '같은 뜻을 맞힌 수'와 '다른 질문에 옛 답을 내준 수'
CACHE_DISTANCE=0.12 docker compose up -d         # 문턱을 바꿔서 띄운다 (기본 0.30)
SEMANTIC_CACHE=false docker compose up -d        # 캐시 없이 띄운다
# 캐시 비우기 — FLUSHALL은 검색 색인까지 지운다. 색인은 앱이 뜰 때 만드니까 앱도 다시 띄운다
docker compose exec redis redis-cli FLUSHALL && docker compose up -d --force-recreate --wait app
```

스코어보드는 맞은 답에 👍를 보내고(대화의 첫 답만 캐시에 들어간다), 회마다 빈 캐시에서 시작한다. 골든 정답을 넣은 채로 재면 서비스가 아니라 정답지를 채점하기 때문이다.

### 작은 모델의 판정 (`redis-cache`)

임베딩 거리만으로는 같은 뜻을 다르게 쓴 질문과, 비슷해 보이지만 답이 다른 질문을 가르지 못한다. 켜면 임베딩은 문턱을 넓혀서 후보만 찾고, 그 답을 내줘도 되는지는 작은 모델이 한 번 더 본다. 기본은 꺼져 있다.

```bash
uv run python scripts/cache_sweep.py --judge     # 임베딩만일 때와 작은 모델의 판정을 붙였을 때를 나란히 (--model gpt-5.4-nano로 모델을 바꿔 본다)
CACHE_JUDGE=true CACHE_DISTANCE=0.30 docker compose up -d   # 문턱을 넓히고, 캐시에서 찾은 답을 작은 모델이 한 번 더 본다 (기본 꺼짐)
```

### 하이브리드 검색 켜 보기 (`hybrid-search`)

```bash
HYBRID_SEARCH=true SEMANTIC_CACHE=false docker compose up -d --wait   # 문서 전체 하이브리드 검색으로 띄운다 — FAQ 확인 · 문서 고르기 없이 검색 한 번 (기본 꺼짐)
RETRIEVAL_LOG=true HYBRID_SEARCH=true SEMANTIC_CACHE=false docker compose up -d --wait   # 청크를 고른 이유(거리 · BM25 순위 · RRF)를 로그에 남긴다 (기본 꺼짐)
docker compose logs app --no-log-prefix --since 2m | uv run python scripts/show_retrieval.py   # 그 로그를 표로 본다
uv run python scripts/retrieval_eval.py            # 검색기만: 문서 안 dense · 전체 dense · BM25 · 하이브리드
```

`retrieval_eval.py`는 compose가 이 컴퓨터에만 열어 둔 Chroma(`localhost:8001`)에 붙는다. 앱과 같은 DB를 본다.

### 맥락을 붙여 다시 색인하기 (`contextual-retrieval`)

```bash
uv run python scripts/contextual_reindex.py inhouse-contextual                  # 청크마다 LLM이 쓴 맥락 한두 문장을 붙여서
uv run python scripts/show_chunks.py inhouse-collection inhouse-contextual      # 같은 청크가 원래 컬렉션과 어떻게 다른지 (--chunk 7 · --question "…")
CHROMA_COLLECTION=inhouse-contextual uv run python scripts/retrieval_eval.py    # 새 컬렉션의 검색기를 잰다 — 앞의 retrieval_eval.py 표(원래 컬렉션)와 견준다
CHROMA_COLLECTION=inhouse-contextual HYBRID_SEARCH=true docker compose up -d --wait   # 서비스를 새 컬렉션으로 옮긴다 (빼고 다시 띄우면 원래대로)
uv run python scripts/ask_repeat.py "법인카드 사용 후 정산 기한은 언제까지인가요?"   # 한 문항을 20번 물어 몇 번 맞는지 센다 (SEMANTIC_CACHE=false로 띄운 채)
```

새 컬렉션은 `server/inhouse_collection/` 안에 같이 저장된다(git에 올리지 않는 폴더). 원래 컬렉션은 그대로 남는다.

### RRF 뒤에 리랭커 (`contextual-retrieval`)

```bash
RERANK=llm RETRIEVAL_LOG=true HYBRID_SEARCH=true SEMANTIC_CACHE=false docker compose up -d --wait             # 작은 모델(gpt-5.4-mini)이 후보를 한 번에 읽고 0~10점
RERANK=cross-encoder RETRIEVAL_LOG=true HYBRID_SEARCH=true SEMANTIC_CACHE=false docker compose up -d --wait   # 리랭커 전용 모델(bge-reranker-v2-m3, CPU) — 처음 한 번 약 560MB를 받는다
docker compose logs app --no-log-prefix --since 2m | uv run python scripts/show_retrieval.py                  # 리랭커 점수 · RRF 순위가 붙은 표
```

- 하이브리드 후보(최대 8개)를 질문과 같이 다시 읽고 줄 세운 뒤 위의 4개만 모델에 넘긴다. `HYBRID_SEARCH=true`일 때만 쓴다. 기본은 `off`.
- 둘 다 청크에 적힌 글만 읽는다. 점수가 같으면 RRF 순서, 점수를 못 받으면 RRF 순서 그대로 간다.
- cross-encoder는 모델을 `rerank_models` 볼륨에 받아 둔다(이미지에는 넣지 않는다). 메모리를 많이 쓴다 — 워커(`WEB_CONCURRENCY`)마다 모델을 하나씩 올린다.

### 모델 라우팅 — 쉬운 질문은 작은 모델로 (`model-routing`)

```bash
LLM_MODEL=gpt-5.4-mini docker compose up -d      # 에이전트의 모델을 통째로 바꿔서 띄운다 (기본 gpt-5.4)
ROUTING=true docker compose up -d                # 질문 난이도 라우터를 켠다 (기본 꺼짐)
docker compose logs app --no-log-prefix | jq -Rr 'fromjson? | select(.message == "routed") | .task_type' | sort | uniq -c   # 분류 결과 세기
```

### 자주 틀리는 질문으로 지시문 후보를 재 보기 (`online-eval`)

```bash
uv run python scripts/prompt_improve.py misses          # data/evidence(스코어보드 근거)에서 답의 50% 이상을 틀린 질문
uv run python scripts/prompt_improve.py propose v2.txt  # 왜 틀리는지 AI가 나눠 보고 → 후보 지시문 server/app/prompts/v2.txt

# 지금 지시문과 후보로 각각 띄워서(캐시는 끄고) 자주 틀리는 질문을 다섯 번씩 묻는다
SEMANTIC_CACHE=false docker compose up -d --wait
uv run python scripts/prompt_improve.py replay
SYSTEM_PROMPT_FILE=v2.txt SEMANTIC_CACHE=false docker compose up -d --build --wait
uv run python scripts/prompt_improve.py replay          # 두 지시문이 나란히 나온다

# 다른 문항이 떨어지지 않았나 — 골든 전체로
SYSTEM_PROMPT_FILE=v2.txt docker compose up -d --wait
uv run python scripts/scoreboard.py "online-eval prompt v2" --runs 3
uv run python scripts/show_scoreboard.py --base contextual-retrieval-3
```

- 최근 몇 분 동안 틀린 답을 모으면 그때 우연히 틀린 것을 고친다. 스코어보드는 강의마다 같은 골든 문항을 물었다 → 설정을 바꿔도 계속 틀리는 질문만 본다(`--min-rate`로 기준을 바꾼다). 캐시가 답한 줄은 세지 않는다.
- `propose`는 질문마다 틀린 답 · 채점 이유 · 그 답을 쓸 때 검색해 온 구절(트레이스) · 맞힌 답을 AI에게 보여 주고 원인을 셋으로 나눈다. `answer`(구절은 있었는데 답이 놓쳤다)만 후보에 넣는다. `retrieval`(구절이 없었다)은 검색을, `grader`(채점기 탓)는 채점 기준을 볼 일이다.
- 설정(`HYBRID_SEARCH` · `CHROMA_COLLECTION` 등)은 `.env`에 둔다. `propose`는 셸의 설정으로 지금 지시문을 읽으니까, 명령 앞에 붙여 컨테이너만 다르게 띄우면 엉뚱한 지시문을 고친다(`고칠 지시문:` 줄로 확인한다). 후보가 이 에이전트에 없는 도구를 부르면(예: 하이브리드 검색인데 `check_faq`) 서버가 뜨지 않는다.
- `replay`는 골든 채점기(`scoreboard.py`와 같은 것)로 채점하고 `data/replays/<지시문>.jsonl`에 쌓는다. 어느 지시문이 답했는지는 트레이스 metadata `prompt`에서 읽는다. `data/evidence`와 따로 둔다 — 다시 물은 답이 자주 틀리는 질문 목록을 바꾸지 않게.
- `판마다`: 같은 지시문도 다시 물으면 맞히는 수가 달라진다. 후보의 판이 전부 지금 지시문의 가장 높은 판보다 높고, 스코어보드 정확도가 기준 줄보다 낮지 않을 때만 바꾼다. 애매하면 `replay`를 더 돌린다(판이 이어서 쌓인다).
- 바꾸기로 했으면 `.env`에 `SYSTEM_PROMPT_FILE=v2.txt`를 적고, 앱을 멈추고 → 캐시를 비우고 → `up -d --build --wait app` 순서로 띄운다. 캐시에 든 답은 옛 지시문이 쓴 답이다.

## 📂 구조

```
1.1 데모와 서비스의 간극 - 상태·동시성·장애·패키징.ipynb  # notebook-demo 노트북
agents/inhouse_agent.py      # 이전 강의의 에이전트 (노트북 셀 스타일)
documents/                   # 사내 문서 7종
datasets/sampled_golden_dataset.csv   # notebook-demo 노트북의 골든 14문항
datasets/service_golden.csv          # 스코어보드의 골든 40문항 — 34문항(위의 14 포함 · 문서 여러 개 · 조건 · 계산)을 대화 6개로 이어서 묻고, 끝에 6문항을 다른 사람이 다시 묻는다 (session 칸)
datasets/conversation_golden.csv      # prompt-caching 꼬리 질문이 이어지는 대화 15턴 (풀어 쓴 질문 · 정답 · 출처)
inhouse_collection/          # 사전 구축 Chroma 벡터DB (문서 7종 임베딩)
server/app/                  # fastapi-server API 서버
  main.py                    # FastAPI 조립 — lifespan에서 에이전트를 한 번 만든다
  agent.py                   # create_inhouse_agent(settings)
  retrieval.py               # 벡터DB 연결 · hybrid-search 문서 전체 하이브리드 검색기 (HYBRID_SEARCH=true일 때만 쓴다)
  rerank.py                  # contextual-retrieval 리랭커 — 하이브리드 후보를 다시 줄 세운다 (RERANK=llm|cross-encoder일 때만 쓴다)
  config.py                  # 설정 (환경 변수) — 대화 기록 DB 주소 database_url (conversation-memory)
  schemas.py · routers/chat.py   # POST /chat (session_id로 대화를 이어 간다) · POST /chat/stream (SSE) · GET /sessions/{id}/messages
  inhouse_agent.py           # notebook-demo 에이전트를 그대로 옮긴 것 (고장 장면용)
client/src/App.jsx           # react-client React 클라이언트 (Vite)
Dockerfile · .dockerignore   # docker-image 이미지
docker-compose.yml           # docker-compose app · Postgres · Chroma · Redis
server/app/observability.py  # tracing-baseline 요청 로그 한 줄
scripts/trace_inspect.py     # tracing-baseline run_id 하나의 트레이스 쪼개 보기
scripts/scoreboard.py        # tracing-baseline 골든 40문항을 API 경계에서 → datasets/scoreboard.csv
scripts/cache_check.py       # prompt-caching 요청의 앞부분을 캐시에서 읽었는지 — LangSmith에서 토큰을 읽는다
scripts/conversation_scoreboard.py  # prompt-caching 15턴을 한 대화로 보내 채점 → datasets/conversation_scoreboard.csv
scripts/show_scoreboard.py   # prompt-caching 스코어보드 csv를 열 맞춘 표로 — 기준 줄과의 차이 %
scripts/batch_grade.py       # batch-api 스코어보드의 채점을 Batch API로 — 절반 값, 몇 분 뒤에
server/app/cache.py          # redis-cache 시맨틱 캐시 — 에이전트 앞에서 찾는 미들웨어 (Redis 8 + redisvl). 넣지는 않는다
server/app/routers/feedback.py  # redis-cache 👍면 그 답을 캐시에 넣고, 👎면 캐시에서 지운다
scripts/seed_cache.py        # redis-cache 골든 정답을 캐시에 넣는다
server/app/cache_judge.py    # redis-cache 캐시에서 찾은 답을 내줘도 되는지 작은 모델이 본다 (CACHE_JUDGE=true일 때만 쓴다)
scripts/cache_sweep.py       # redis-cache 캐시 문턱 고르기 — datasets/paraphrases.csv로 거리만 잰다
scripts/contextual_reindex.py  # contextual-retrieval 청크 앞에 LLM이 쓴 맥락을 붙여 새 컬렉션에 색인
scripts/show_chunks.py       # contextual-retrieval 같은 청크를 컬렉션마다 — 붙인 글 · 임베딩이 움직인 거리 · 질문 하나에서의 순위
scripts/ask_repeat.py        # contextual-retrieval 한 문항을 여러 번 물어 몇 번 맞는지 센다 — 스코어보드와 같은 자리에서 묻고 같은 채점기로 채점
scripts/retrieval_eval.py    # hybrid-search 검색기만 재기 — 상위 k개 안에 근거(datasets/retrieval_evidence.csv)가 있나
scripts/show_retrieval.py    # hybrid-search 검색 로그(RETRIEVAL_LOG=true)를 표로 — 청크를 왜 골랐는지 거리 · BM25 · RRF로
server/app/routing.py        # model-routing 질문 난이도 라우터 (ROUTING=true일 때만 쓴다)
scripts/prompt_improve.py    # online-eval 자주 틀리는 질문(misses) → 원인을 나눠 지시문 후보(propose) → 그 질문을 다시 묻고 골든 채점기로(replay)
data/replays/                # online-eval replay 결과 — 지시문마다 한 파일 (data/는 git에 안 올린다)
server/app/prompts/          # online-eval 바꿔 볼 지시문 파일을 두는 곳 (SYSTEM_PROMPT_FILE로 고른다)
```
