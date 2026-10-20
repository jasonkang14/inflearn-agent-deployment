# 검증 로그

> 이 저장소(회차별 태그 23개)가 실제로 동작하는지, 각 회차의 "고장 → 수리 → 증명"이 재현되는지 기록한다.
> 원본 명령 출력은 `lectures/evidence/<회차>/`(강사용, gitignore)에 있다.

## 검증 이력

| 일자 | 대상 | 방식 | 결과 |
|---|---|---|---|
| 2026-08-15 | 답안지 최종 코드 | 전 회차 runbook 실행 | 23/23 동작 ($0.00787 → $0.00276, −65%) |
| 2026-08-23 | `~/agent-deployment-backtest` | 수강생 관점 독립 재구현(회차별 태그) | ✅10 ⚠️12 ❌0 (−62%) |
| **2026-09-27** | **이 저장소(재구축, 태그 23개)** | 회차별 커밋 직후 스모크 + 6.2/9.1/10.2 골든 재측정 | **23/23 동작, 아래 표** |
| 2026-09-27 | 이 저장소, 태그별 재검증 | `lectures/tools/verify_tags.sh` — 태그마다 별도 worktree에서 `uv sync --frozen` → import → 서버 기동(8010) → `/healthz` → `/chat` 1회 | **23/23 통과** (`lectures/evidence/verify_tags.txt`) |
| **2026-10-20** | **1.2를 2.1에 합친 뒤(태그 22개)** | `verify_tags.sh` — 위와 같은 방식 + 6.1~10.2는 `python -P -c 'import app.config'`(설치 확인), `set -o pipefail` | **22/22 통과** — 서버 21개 healthz·/chat, 설치 확인 12개 (`lectures/evidence/verify_tags-fold-1.2.txt`) · Docker 5.2(app 미설치)·6.1(editable) 이미지 healthy |

## 요약 (2026-09-27, 이 저장소)

| | Before (6.2 baseline, sources v2) | After (10.2 final · cold) | After (10.2 final · warm) |
|---|---|---|---|
| 비용/요청 | $0.007836 | **$0.002344 (−70%)** | **$0** |
| p50 지연 | 4.71s | 5.92s (**+26%**, 라우팅의 mini 지연) | **0.21s** |
| TTFT | 4.49s | 5.24s (+17%) | 0.21s |
| RPS (hey -n 8 -c 4) | 0.89 | 14.7 (캐시 적중 처리량) | 12.2 |
| 정확도 | 1.000 | 1.000 (유지) | 1.000 |
| 검색 recall (strict) | 0.929 (천장 13/14) | 0.929 (유지) | 0.929 |

전 플래그 = CACHE_PRIMER · ROUTING · SEMANTIC_CACHE=redis · FALLBACKS + CHROMA_COLLECTION=inhouse-contextual · workers=2 (HYBRID_SEARCH 제외 — 9.1 서비스 측정에서 비용만 올림).
**정직한 결론**: 최적화의 성과는 "비용 −70% + 캐시 적중 시 p50 0.2s·처리량 ×14"이며, 콜드 경로 지연 +26%는 대가다. 정확도·recall은 개선이 아니라 유지(베이스라인이 이미 천장).

## 회차별 증명값 (2026-09-27)

| 회차 | 고장 | 수리 후 증명 |
|---|---|---|
| 1.2 (2026-10-20 2.1에 합쳐짐) | `.env` 없이 `import agents.inhouse_agent` → OpenAIError · import 8.0s · `scripts/ask.py` → ModuleNotFoundError(build-system 없음) | `.env` 없이 `import app.agent` 0.7s 부작용 0 · ask.py 루트/`scripts/` 동일 답 · 조립 0.1s |
| 2.1 | — | `POST /chat` 3.4s $0.0051 · `{}` → 422 봉투 · 404 봉투 |
| 2.2 | 창 2개: A 2.9s, **B 7.2s**(A 뒤에서 대기) | 브라우저 대화 OK |
| 2.3 | blocking x4: 대기 0/2.0/4.1/6.1s, 전체 8.7s, hey RPS 0.48 p50 8.4s | ainvoke x4: 대기 0, p50 2.3s, hey **RPS 1.84 p50 2.1s** · 스레드풀 변형 2.2s |
| 3.1 | 세션 없음 기억상실 · localStorage 탭 2개 = 같은 세션(B가 A의 '철수'를 앎) · 재시작 → 증발 | sessionStorage → 세션 격리 · 4단계 전부 예상대로 |
| 3.2 | 재시작 증발 | Postgres 풀 → **재시작 후 '영희' 기억** · 4 테이블 · 기록 API · 새로고침 복원 + 후속 질문 '지민' 기억 |
| 4.1 | `/chat` TTFB 6.13s = total · `?raw=1` 스트림에 'No'·문서명·Document 덤프 누출 | 노드 필터 → TTFT 4.62s vs 전체 4.79s (토큰 44) · 창 2개 동시 스트리밍 |
| 4.2 | 첫 토큰까지 ~5s 침묵 | **첫 진행 신호 0.67s**(check_faq) → 첫 토큰 5.09s → done 5.24s · 브라우저 칩 0.51s |
| 5.1 | `COPY . .`: 컨텍스트 564MB, 이미지 **1.59GB, .env·.venv(393M) 포함** · env 없이 → OpenAIError · DB localhost → refused | 멀티스테이지: 컨텍스트 1.5KB, 875MB, .env 없음 · `host.docker.internal` → healthz 응답 3s, docker health `healthy` |
| 5.2 | `up -d`만 → version 0.5.2 유지 | `up -d --build` 9s, 4 서비스 · HttpClient 26청크 · down/up → 세션 2메시지 생존 |
| 6.1 | uvicorn 한 줄 로그(ID·비용 없음) | X-Request-ID 에코 · JSON 로그(latency_ms·cost·tokens) · 트레이스 범인 **check_faq 2.79s(41%) / VectorStoreRetriever 2.09s(31%)** |
| 6.2 | 기준선 없음 | **$0.007973 · p50 4.62s · TTFT 4.41s · RPS 0.87 · acc 0.929 · recall 0.786**(v1 정의, lenient 0.857) |
| 7.1 | 프리픽스(system 147 + tools) < 1,024 → 같은 질문 3회 cache_read 0 | 프라이머 954토큰 → cache_read 2304→2432 · **원샷 비용 $0.0083→$0.0127(↑)** · 멀티턴 3/5 적중 · TRIM_MODE=naive → **400** |
| 7.2 | 전부 gpt-4.1 $0.0109 | simple → mini **$0.0021(−80%)**, 도구 내부까지 mini · complex → gpt-4.1 · 단일 요청 지연 6.4→6.9s (골든 p50은 백테스트에서 +98%) |
| 7.3 | — | 14건 제출 → 완료 · 동기 $0.00084 → 배치 **$0.00042(50%)** |
| 8.1 | memory × 워커 2: pid 10·9 **각자 miss** | Redis: miss 1회 후 양 pid hit 0.2s · 창 2개 **A 5.7s miss → B 287ms hit** · 적중 후 후속 질문 맥락 유지(4메시지) · 임계값 **균형점 없음**(0.883 vs 0.887) · 0.80에서 해외 출장 → 국내 답 오적중 |
| 9.1 | dense 0.929 · BM25 0.929(다른 문항 놓침) | 검색기 **hybrid 1.000** · +TinyBERT 0.929 · +MultiBERT 0.857 · 서비스 hybrid: $0.0114(+45%) acc 0.929 recall 0.857(개선 없음) · 베이스라인 v2: acc 1.0 recall 0.929 |
| 9.2 | 굵은 26청크 dense 0.929 | contextual 18청크 dense **1.000** · **대조군(재분할만) 1.000** → 순효과 0 · CHROMA_COLLECTION 전환 동작 |
| 9.3 | v1만 → 개정 전 답 · v2 추가 → 버전 [2,1,2] 혼재 | stale 삭제 → 최신 필터 'SSO 인증 필수' ✓ · 잔여 v1 0 · 재실행 멱등 |
| 9.4 | 이름 필터 없음: 최근 40런 = chat 1 / EnsembleRetriever 25 / BM25 14 | `eq(name,"chat")` → 60런·60질문·골든 14 · 0.929 → 0.929 **기각** |
| 10.1 | 장애 50% 폴백 off → **6/6 500** · `with_fallbacks` → `bind_tools` AttributeError · 스트림 → error 이벤트 | 폴백 on → 6/6 200 · 부하 중 8/8 200 · 장애 100% → **mini 12s** · 스트림 done model=mini · pass^2 1.0(우회) vs 동일 답변률 1.0(미우회) |
| 10.2 | — | 위 요약표 |

## 환경 · 비용

- macOS Apple Silicon · Python 3.13.6 · uv 0.8.8 · Docker 29.7(colima — Docker Desktop 미설치, **촬영 전 Docker Desktop에서 1회 스모크 필요**) · hey · Playwright chromium
- 이 재구축·검증의 API 비용 ≈ $2 (골든 5회 + 스모크 + 9.2 재색인 + 9.4 루프 + 배치)

## 재실행 runbook

README.md의 "회차별 runbook" 참조. 플래그 조합은 compose `app.environment`에 선언된 것만 전달된다.
