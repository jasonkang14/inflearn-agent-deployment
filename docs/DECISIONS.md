# DECISIONS — 설계 결정 & 함정

> "왜 이렇게 했나"를 남겨, 다음 세션이 같은 고민을 반복하지 않도록 한다.
> 현재 상태는 [PROGRESS.md](PROGRESS.md), 남은 작업은 [ROADMAP.md](ROADMAP.md), 검증은 [VALIDATION.md](VALIDATION.md).

## 강의 설계 결정 (2026-08-15 합의)

1. **최적화 강의를 이 강의 Part 2로 병합** — 배포→최적화 단일 강의(10장 23회차). 최적화는 노트북이 아니라 **돌아가는 서비스 위에서** 적용·재측정한다.
2. **배포 범위는 Docker Desktop 로컬까지** — 클라우드 배포는 비목표.
3. **인증·멀티테넌시 비목표** — 사용자 = 브라우저 탭(sessionStorage 세션).
4. **클라이언트는 바닐라 JS 한 파일** — StaticFiles 동일 오리진(CORS 불필요). "고장→수리→증명"의 증명 도구(창 2개 데모 5회: 2.2·2.3·3.1·4.1·8.1).
5. **강의 철학: 고장 → 수리 → 증명** — 무너지는 것을 먼저 보여준 뒤 도입, 수리는 API 경계에서 잰 숫자로 증명. 스코어보드는 이전 강의 스키마 + ttft_s·rps.

## 회차 코드 제공 방식 (2026-09-27 확정 — 기획서 미결 #4)

6. **git 태그 22개(2026-10-20 — 처음엔 23개, 1.2를 2.1에 합침 → 결정 23), 선형 히스토리.** 태그 = 회차 종료 상태. `git checkout 2.2` = 2.3 시작점, `git diff 2.2 2.3` = 그 회차의 변경.
   백테스트(`~/agent-deployment-backtest`)가 같은 방식으로 23/23 재현에 성공한 것이 근거. 대안(chapters/ 스냅샷·브랜치)은 diff 보기가 불편하거나 병합이 어려움.
7. **답안지 레이아웃(app/routers·checkpoints.py …)을 기준으로 재구축**하고 백테스트에만 있던 코드를 회차별로 이식. 이식분: 턴 경계 트리밍, 미들웨어 폴백, `two_windows.py`, 클라이언트 스냅샷, request_id/run_name, ttft·rps 스코어보드, 첫 질문 캐싱·`aupdate_state`, `--no-context` 대조군, `scoreboard_compare.py`, `submit|check|collect` 배치.
8. **회차마다 파일 하나가 늘어나는 구조**: 2.1 `schemas.py` · 3.1 `checkpoints.py` · 4.1 `streaming.py`+`chat_service.py` · 6.1 `observability.py` · 7.2 `routing.py` · 8.1 `caching.py` · 10.1 `reliability.py`. 라우트는 `routers/chat.py`에 유지.
9. **`app/chat_service.py`는 4.1에서 생긴다** — `/chat`과 `/chat/stream`이 같은 헬퍼(sources·usage·run_config)를 쓰는데, 라우터 모듈을 서로 import하면 순환이 생기기 때문. 이후 pick_agent(7.2)·is_first_turn/remember_cached_turn(8.1)·answered_by(10.1)도 여기에.
10. **의존성·compose 환경 변수도 회차별로 추가** — 5.1 이미지는 Part 1 의존성만(pandas·flashrank·redis·bm25 없음). `[tool.uv] exclude-newer = 2026-08-24`로 회차별 `uv lock`이 검증된 스택(langchain 1.3.16 · openai 3.3.1 · chromadb 1.5.9)으로 결정적으로 풀린다.
11. **강의 자료(`lectures/`)는 gitignore** — 어느 태그를 checkout해도 워킹트리에 남는다(강사용). git으로 백업되지 않으므로 별도 보관 필요.

## 기술 결정

12. **Chroma 런타임 복사본** — 제공 자산 `inhouse_collection/`은 읽기 전용 시드. Chroma는 열기만 해도 sqlite/HNSW를 수정하므로 2.1(옛 1.2)부터 `data/chroma/`(gitignore)로 복사해 쓴다(`app/retrieval.ensure_local_store`, `scripts/chroma_data.sh`). 이게 없으면 서버를 띄울 때마다 추적 파일(`chroma.sqlite3`·HNSW)이 수정돼 `git status`가 늘 더럽고, `git add .` 한 번에 바이너리가 커밋된다(태그 간 동일 파일이라 checkout은 막히지 않고 변경이 조용히 따라다닌다). 5.2 컨테이너도 같은 복사본을 마운트.
13. **Chroma는 전용 컨테이너**(`chromadb/chroma:1.5.9`, 클라이언트 `chromadb==1.5.9`와 일치 필수). 멀티 워커 동시 쓰기 회피 + 9.2/9.3의 쓰기가 서비스 중에도 안전.
14. **스트리밍은 SSE `data: {json}` 프레임, `type` 필드가 이벤트 종류** — session·token·tool_start·tool_end·done·error. `langgraph_node=="model"` 필터 필수(`?raw=1`이 고장 스위치). `stream_usage=True` 없으면 done의 비용이 0.
15. **미들웨어는 sync·async 둘 다 구현**(`TrimHistoryMiddleware(AgentMiddleware)`) — 서비스는 ainvoke/astream, 노트북·스크립트(옛 `scripts/ask.py`, 10.1 `fallback_demo.py`)는 invoke. 한쪽만 만들면 반대쪽이 NotImplementedError로 전부 죽는다(실제로 밟음).
16. **재시도·폴백은 LangChain 1.x 미들웨어** `[ModelFallbackMiddleware(mini), ModelRetryMiddleware(on_failure="error")]` 순서(첫 항목이 바깥) = 재시도 후 폴백. `with_fallbacks`를 `create_agent(model=)`에 넘기면 생성은 되고 요청 때 `bind_tools` AttributeError. `retry_attempts=2` 기본(모델 노드마다 백오프가 반복되므로 3이면 요청이 20초).
17. **응답 `model`은 실제로 답한 모델**(`response_metadata.model_name`) — 폴백이 동작해도 설정값을 내보내면 지표에서 장애가 사라진다.
18. **시맨틱 캐시는 "세션의 첫 질문"에만** + 적중 시 `aupdate_state`로 세션 기록. "세션 없는 요청만"은 클라이언트가 세션 ID를 언제 만드느냐에 기댄다 — 우리 클라이언트는 첫 요청에 null을 보내 우연히 동작하지만, ID를 먼저 만드는 클라이언트(백테스트)는 영원히 미적중. 임계값 0.85 기본 — 균형점은 없다(오적중 0.887 > 정상 최대 0.883). **0.85에서도 해외/국내 오적중이 난다**(`cache_sweep.py`), 0.90이면 사실상 같은 질문만 적중 — 기본값은 촬영 전 결정 사항.
19. **`sources` = 실제 회수된 청크의 source**(9.1부터). 라우팅 결정으로 세면 검색 방식이 바뀔 때 recall이 뒤집힌다. 6.2 베이스라인은 두 정의로 각각 기록해 두었다.
20. **재순위는 서비스 기본 경로에서 제외** — hybrid 1.000 > +TinyBERT 0.929 > +MultiBERT 0.857(이 저장소 재측정 2026-09-27). 단 EnsembleRetriever는 중복 제거 후 최대 8청크를 돌려주고 재순위는 4청크로 자르므로 같은 k의 비교가 아니다 — 재순위(4) vs dense(4)로 봐도 이득은 없다. 150MB 모델·메모리 비용까지. "측정으로 판단"의 소재.
21. **라우팅 시 도구 내부 LLM까지 mini** — 팩토리 구조라 가능. 노트북은 도구가 전역 gpt-4.1을 물어 절감이 반쪽이었다.
22. **에러 응답 봉투 `{"error": {type, message, details}}`** — 2.1부터. Starlette HTTPException(404 포함)도 같은 봉투.
23. **1.2(노트북 코드를 패키지로)를 2.1에 합침 (2026-10-20).** 1.2는 스크립트(`scripts/ask.py`)를 진입점으로 `[build-system]`(편집 가능 설치)을 넣었지만,
    FastAPI 서버는 `uvicorn app.main:app`을 저장소 루트(컨테이너는 WORKDIR)에서 띄워 app 패키지를 설치 없이 찾는다 — 실측: `[build-system]` 없이 uvicorn·server.sh·5.2 이미지 모두 정상.
    설정도 Settings(pydantic-settings `env_file` + `extra="ignore"`)와 진입점의 `load_dotenv`가 같은 `.env`를 따로 읽었다(env_file 값은 os.environ에 안 올라가서 OpenAI 키용 load_dotenv가 어차피 필요).
    → **Settings는 os.environ만 읽고, `.env` → os.environ은 `app/main.py` 한 줄**(컨테이너는 compose `env_file`) — Settings·OpenAI·LangSmith가 같은 곳을 본다.
    `[build-system]`은 첫 `import app` 스크립트가 나오는 6.1로. `fastapi[standard]`(`fastapi dev/run`)는 쓰지 않는다 — 같은 uvicorn을 감싸고 13개 패키지를 더 데려온다.
    태그 2.1~10.2는 트리 변환으로 재작성(줄 수 보존 → 회차별 해설 줄 번호 유지), 회차별 diff는 2.1·6.1 외 동일. 옛 이력: 브랜치 `archive/pre-fold-1.2`. 검증 `lectures/evidence/verify_tags-fold-1.2.txt` 22/22.

## 함정 기록 (재발 방지 — 대부분 수업 소재)

- **Dockerfile 주석은 별도 줄에** — `COPY prompts ./prompts   # 주석`은 "#"을 소스로 해석해 빌드 실패. 이 빌드에서 실제로 밟아 7.1·7.2 스모크가 구 이미지로 돌았다. `docker compose up -d --build`가 실패해도 기존 컨테이너는 계속 뜨므로 **빌드 로그를 확인**할 것.
- **compose는 선언 안 된 호스트 env를 조용히 무시** — 새 플래그는 반드시 `app.environment`에 추가(`CHROMA_COLLECTION`이 답안지에서 빠져 있었음).
- **코드 수정 후 `--build` 누락** → 구버전 이미지가 그대로 뜬다(/healthz의 version으로 확인).
- **localStorage는 탭 간 공유** → 창 2개 데모가 깨진다(두 탭이 같은 세션). sessionStorage로.
- **`.dockerignore`는 `COPY . .`일 때만 의미가 있다** — 고장 시연은 초심자형 Dockerfile(`docker/Dockerfile.naive` + 빈 `Dockerfile.naive.dockerignore`)로.
- **컨테이너 안의 localhost는 자기 자신** — 호스트 Postgres는 `host.docker.internal`. env 없이 띄우면 키 누락보다 먼저 다른 오류가 날 수 있다(lifespan 순서).
- **프라이머는 원샷 트래픽에서 비용을 올린다**(3도구 경로 $0.0083 → $0.0127) — 반복·멀티턴에서만 이득. 트래픽 패턴 조건부 최적화.
- **메시지 개수 트리밍 → OpenAI 400**(tool_calls/ToolMessage 짝 깨짐), `trim_messages(start_on=human)` → 빈 입력 무한 루프. 턴 경계로.
- **hey로 잰 8.1 이후 RPS는 캐시 적중 처리량** — 스코어보드 주석 필수.
- **정확도 1문항 차이는 노이즈**(±7.1%p) — 같은 설정을 두 번 재면 0.929↔1.0이 뒤집힌다. 골든 14문항의 해상도 한계.
- **flashrank가 루트 로거를 INFO로** 올려 httpx 로그가 쏟아진다 — 스크립트에서 낮춘다.
- **`load_dotenv()`는 호출 파일 위치 기준** — 모든 스크립트는 `load_dotenv(ROOT / ".env")`.
