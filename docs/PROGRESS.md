# PROGRESS — 현재 상태

> 기준일: 2026-09-27. 남은 작업은 [ROADMAP.md](ROADMAP.md), 결정 근거는 [DECISIONS.md](DECISIONS.md), 검증은 [VALIDATION.md](VALIDATION.md).

## 지금 어디까지 왔나

**단계: 회차별 코드 체크포인트(git 태그 22개 — 2026-10-20 1.2를 2.1에 합침) + 강의 자료(개요·데모 노트·낱말 대본) 완료. 촬영 전 리허설 단계.**

| 마일스톤 | 상태 |
|---|---|
| 커리큘럼 설계 (배포+최적화 병합, 10장 23회차) | ✅ [CURRICULUM.md](CURRICULUM.md) |
| 답안지 코드 + 엔드투엔드 검증 (2026-08-15) | ✅ |
| 수강생 관점 백테스트 (2026-08-23, `~/agent-deployment-backtest`) | ✅ 23/23 재현, 발견 사항 F-* |
| **회차별 git 태그 23개 재구축 + 회차별 스모크** (2026-09-27) | ✅ [VALIDATION.md](VALIDATION.md) |
| **1.2를 2.1에 합침 — 태그 22개, 서버 중심 설정(Settings는 os.environ) · `[build-system]`은 6.1** (2026-10-20) | ✅ verify_tags 22/22 · [DECISIONS.md](DECISIONS.md) 23 |
| **강의 자료 `lectures/`** (README·STYLE·MANIFEST·회차별 script/demo/transcript/changes.patch·evidence) | ✅ (gitignore — 별도 백업 필요) |
| Docker Desktop 스모크 · 창 2개 육안 리허설 · 촬영 | ⬜ 사용자 |

핵심 숫자: 베이스라인 $0.0078/p50 4.7s/acc 1.0/recall 0.929 → 최종(cold) **$0.0023(−70%)**/p50 5.9s(+26%)/acc 1.0/recall 0.929 · 최종(warm) $0/p50 0.21s. 원본: `datasets/scoreboard.csv`.

## 저장소 지도

- 태그 `1.1` … `10.2` — 회차 종료 상태. `git diff <이전> <회차>`가 그 회차의 코드.
- `lectures/<회차>-<제목>/` — `script.md`(개요) · `demo.md`(데모 노트) · `transcript.md`(낱말 대본) · `changes.patch`
- `lectures/README.md` — 강의 지도(아크 표·서사 사슬·인프라 매트릭스) · `lectures/STYLE.md` — 대본 규약 · `lectures/MANIFEST.md` — 회차별 파일 매니페스트
- `lectures/evidence/<회차>/` — 이 저장소로 잰 원본 출력 · `lectures/evidence/backtest/<회차>/` — 2026-08-23 독립 재구현의 증거
- `docs/CURRICULUM.md` — 기획서 (인프런 제출용 00~03 + 내부용 회차 상세; 23회차로 정정)

## 환경 스냅샷 (이 머신)

- Docker는 colima (`colima start --cpu 2 --memory 4`). compose 스택은 이 저장소 기준으로 떠 있을 수 있음 (`docker compose ps`).
- `.env`는 강의용 4키(OPENAI, LANGSMITH_*)만. 촬영 전 키 교체 권장.
- 답안지 원본은 `~/inflearn-agent-deployment.final/`(2026-09-27 스냅샷), 백테스트는 `~/agent-deployment-backtest/`.
