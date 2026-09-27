# AI 에이전트 배포와 최적화 (노트북에서 실서비스까지)

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다.

노트북에서만 돌던 사내 문서 Q&A 에이전트(이전 강의 「에이전트 평가」의 `agents/inhouse_agent.py`)를
여러 사용자가 동시에 쓰는 컨테이너 서비스로 배포하고(Part 1, 1~5장), 그 위에서 비용·속도·정확도·신뢰성을
숫자로 최적화합니다(Part 2, 6~10장).

> 기획서: [docs/CURRICULUM.md](docs/CURRICULUM.md)

## 🎯 강의 철학 — 고장 → 수리 → 증명

매 회차 현재 빌드가 무너지는 것을 먼저 시연하고(얼어붙는 두 번째 사용자, 재시작하면 증발하는 대화),
고친 뒤, API 경계에서 측정한 숫자(RPS·p50·TTFT·비용/요청·정확도·recall)로 증명합니다.
브라우저 창 2개를 나란히 놓는 것이 이 강의의 시그니처 데모입니다 (2.2 · 2.3 · 3.1 · 4.1 · 8.1).

## 🚀 시작하기

```bash
uv sync                      # 의존성 설치 (app 패키지 포함)
cp .env.sample .env          # OPENAI_API_KEY, LANGSMITH_* 입력
uv run python -c "import app.main"   # 스모크: import에 부작용이 없다 (벡터DB·LLM은 기동 때 lifespan에서)
scripts/server.sh start      # Part 1 (2.1~4.2): 호스트 uvicorn → http://localhost:8000
```

5.2부터는 전체 스택(app + Postgres + Chroma + Redis)을 compose로 띄웁니다:

```bash
scripts/chroma_data.sh            # 벡터DB 런타임 복사본 준비 (최초 1회 또는 리셋)
docker compose up -d --build      # 코드를 고쳤으면 --build 를 잊지 말 것 (/healthz 의 version 으로 확인)
open http://localhost:8000
# Part 2 스위치는 호스트 환경 변수로 (compose environment 에 선언된 것만 전달된다)
CACHE_PRIMER=true ROUTING=true SEMANTIC_CACHE=redis FALLBACKS=true UVICORN_WORKERS=2 docker compose up -d --build
docker compose down               # 세션 기록은 볼륨(pgdata)에 남는다
```

## 📚 회차별 체크포인트 (git 태그)

회차마다 커밋 하나와 태그 하나(`1.1` … `10.2`)가 있습니다. 태그는 **그 회차가 끝난 시점**의 코드입니다.

```bash
git tag                   # 회차 목록
git checkout 2.2          # 2.3 회차를 시작하는 상태로
git diff 2.2 2.3          # 2.3 회차에서 바뀐 것만
git checkout main         # 최종 상태로 복귀 (태그를 옮겨 다니면 uv sync 를 다시)
```

| 장 | 회차 | 고장 → 수리 → 증명 |
|---|---|---|
| 1 | 1.1 노트북 데모 | 노트북에선 잘 되는 에이전트 — 골든 14문항으로 비용·p50·정확도를 먼저 잰다 |
| 2 | 2.1 노트북 → FastAPI · 2.2 클라이언트 v1 · 2.3 동시성 | import만 해도 벡터DB가 뜨는 노트북 코드 → Settings·팩토리·lifespan 1회 조립 · 창 2개에서 두 번째 창이 얼어붙음(sync invoke) → ainvoke → RPS 0.48→1.84 |
| 3 | 3.1 인메모리 세션 · 3.2 Postgres | 요청마다 기억상실 / 재시작 시 증발 → checkpointer·Postgres 풀 → 새로고침 복원 |
| 4 | 4.1 SSE 토큰 · 4.2 진행 이벤트 | 6초 침묵 → 토큰 스트림(TTFT는 거의 그대로) → 진행 이벤트 첫 신호 0.7s |
| 5 | 5.1 Dockerfile · 5.2 compose | `COPY . .`이 .env를 이미지에 → 멀티스테이지·.dockerignore → 스택 한 방 기동 |
| 6 | 6.1 트레이싱·로깅 · 6.2 베이스라인 | "왜 느린지 모름" → request_id로 로그↔트레이스 연결 → 스코어보드 첫 행 |
| 7 | 7.1 프롬프트 캐싱 · 7.2 라우팅 · 7.3 Batch | cached_tokens=0 → 프라이머·턴 경계 트리밍 → mini 라우팅 −80% (지연은 같은 날 재야 안다: +5%~+98%) |
| 8 | 8.1 시맨틱 캐시 → Redis | 워커 2개 = 콜드 캐시 2개 → Redis 공유 → 다른 사용자 질문 즉답 0.3s |
| 9 | 9.1 하이브리드 · 9.2 Contextual · 9.3 최신화 · 9.4 프롬프트 개선 | 검색기 recall은 개수를 맞춰 비교 · 서비스 recall(정의·천장) · 대조군 · 결정적 id + 옛 판 삭제 · 채택/기각 루프 |
| 10 | 10.1 폴백·재시도 · 10.2 최종 비교 | 장애 주입 100%에서도 200(mini) · 같은 날 기준선과 전 축 비교(비용 −72%, 콜드 RPS는 캐시 우회) |

## 📂 구조

```
agents/inhouse_agent.py   # 원본 (노트북 셀 스타일) — 2.1의 Before (수정 금지)
app/
  config.py               # 설정 + Part 2 최적화 스위치 (환경 변수로 켬)
  agent.py                # create_inhouse_agent() 팩토리 · 프라이머 · 트리밍 미들웨어
  retrieval.py            # 벡터DB 연결(로컬 복사본 ↔ Chroma 서버) · dense ↔ 하이브리드 검색
  main.py                 # FastAPI 조립 (2.1~), lifespan에서 에이전트 1회 조립
  routers/chat.py         # /chat · /chat/stream(SSE) · /sessions/{id}/messages
  routers/demos.py        # 2.3 '고장' 보존용 (/demo/chat-blocking · chat-threadpool)
  chat_service.py         # 두 엔드포인트가 공유하는 조립 헬퍼 (sources·usage·run_config·라우팅·캐시 게이트)
  streaming.py            # SSE 생성기 (토큰 · 진행 이벤트 · 캐시 적중 · error)
  schemas.py              # 요청/응답 스키마 (회차마다 필드가 늘어남)
  checkpoints.py          # 3장: memory ↔ postgres(커넥션 풀) 세션 저장소
  caching.py              # 8.1: in-process ↔ Redis 시맨틱 캐시
  routing.py              # 7.2: 난이도 라우팅 (mini ↔ gpt-4.1)
  reliability.py          # 10.1: 재시도·폴백 미들웨어 + 장애 주입
  observability.py        # 6.1: 요청 ID + JSON 구조화 로그
  pricing.py              # 2.1~: 요청당 비용 (캐시 할인 반영)
static/index.html         # 한 파일짜리 클라이언트 — fetch → 세션 → SSE → 캐시 배지로 진화
static/lessons/           # 회차별 클라이언트 스냅샷 (2.2 · 3.1(localStorage 고장판 포함) · 3.2 · 4.1 · 4.2 · 8.1)
prompts/primer.txt        # 7.1 캐시 프라이머 (문서 카탈로그·규칙·예시)
scripts/                  # 회차별 데모·측정 도구 (아래 runbook)
docker/Dockerfile.naive   # 5.1 고장 재현용 (COPY . .)
Dockerfile · docker-compose.yml   # 5장: app + Postgres + Chroma + Redis
documents/ datasets/ inhouse_collection/   # 이전 강의 재사용 자산 (inhouse_collection은 읽기 전용 시드 → data/chroma 복사본 사용)
```

## 🧪 회차별 runbook

```bash
uv run uvicorn app.main:app                                         # 2.1 (저장소 루트에서 — server.sh의 포그라운드판)
scripts/server.sh start|stop|restart|logs                           # 2.1~4.2 호스트 서버
uv run python scripts/two_windows.py --a "질문A" --b "질문B"          # 창 2개 자동화 (2.2·2.3·3.1·4.1·8.1)
uv run python scripts/loadtest.py /demo/chat-blocking 4 ; ... /chat 4   # 2.3
scripts/hey.sh "질문" 8 4 /chat                                     # 2.3·6.2·10.1 RPS
uv run python scripts/session_demo.py                               # 3장 (재시작 포함)
scripts/postgres.sh start|stop|psql                                 # 3.2 (compose 전)
uv run python scripts/smoke_stream.py "질문" [--raw]                 # 4장 TTFT·진행 신호 (·누출 확인)
scripts/chroma_data.sh && docker compose up -d --build              # 5.2
uv run python scripts/trace_inspect.py <request_id>                 # 6.1
uv run python scripts/scoreboard_api.py "stage" --note ""           # 6.2·7.x·8.1·9.1·10.2
uv run python scripts/cache_demo.py [--turns 5]                     # 7.1
uv run python scripts/batch_job.py submit|check|collect             # 7.3
uv run python scripts/cache_sweep.py                                # 8.1 임계값
CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/retrieval_eval.py [--rerank]     # 9.1
CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/contextual_reindex.py [--no-context]   # 9.2
CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/freshness_demo.py                # 9.3
CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/prompt_improve.py [--dry-run]    # 9.4
uv run python scripts/fallback_demo.py [--naive]                    # 10.1 (서버는 FAULT_INJECT=rate_limit:0.5 로)
uv run python scripts/pass_k.py 2 5                                 # 10.1
uv run python scripts/scoreboard_compare.py                         # 10.2
```

측정 결과는 `datasets/scoreboard.csv`에 누적되고, 문항별 근거는 `data/evidence/`(gitignore)에 남습니다.
