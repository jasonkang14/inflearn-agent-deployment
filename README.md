# AI 에이전트 배포와 최적화

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다. 강의마다 폴더가 하나씩 있고, 폴더에는 그 강의까지의 코드가 들어 있습니다. 듣고 있는 강의의 폴더로 들어가서 그 폴더의 `README.md`를 따라 하면 됩니다.

| 강의 | 폴더 | 브랜치 |
|---|---|---|
| 1. 강의 소개 및 수강 권장 방법 | — | — |
| 2. 데모와 서비스의 간극: 상태·동시성·장애·패키징 | [`02_데모와_서비스의_간극_상태·동시성·장애·패키징`](02_데모와_서비스의_간극_상태·동시성·장애·패키징/) | `notebook-demo` |
| 3. FastAPI로 감싸기: 노트북 에이전트 ➡️ POST API | [`03_FastAPI로_감싸기_노트북_에이전트_POST_API`](03_FastAPI로_감싸기_노트북_에이전트_POST_API/) | `fastapi-server` |
| 4. 클라이언트 붙이기: CORS와 동시 요청 | [`04_클라이언트_붙이기_CORS와_동시_요청`](04_클라이언트_붙이기_CORS와_동시_요청/) | `react-client` |
| 5. 데이터베이스 연결하기: 에이전트와 대화 이어가기 | [`05_데이터베이스_연결하기_에이전트와_대화_이어가기`](05_데이터베이스_연결하기_에이전트와_대화_이어가기/) | `conversation-memory` |
| 6. 사용자 경험 개선: 스트리밍과 진행상황 공유 | [`06_사용자_경험_개선_스트리밍과_진행상황_공유`](06_사용자_경험_개선_스트리밍과_진행상황_공유/) | `streaming` |
| 7. Docker 활용을 위한 Dockerfile 작성 | [`07_Docker_활용을_위한_Dockerfile_작성`](07_Docker_활용을_위한_Dockerfile_작성/) | `docker-image` |
| 8. docker-compose를 활용한 의존성 관리 | [`08_docker-compose를_활용한_의존성_관리`](08_docker-compose를_활용한_의존성_관리/) | `docker-compose` |
| 9. 트레이싱과 구조화 로깅 그리고 최적화 baseline | [`09_트레이싱과_구조화_로깅_그리고_최적화_baseline`](09_트레이싱과_구조화_로깅_그리고_최적화_baseline/) | `tracing-baseline` |
| 10. Prompt Caching과 대화 이력 관리 | [`10_Prompt_Caching과_대화_이력_관리`](10_Prompt_Caching과_대화_이력_관리/) | `prompt-caching` |
| 11. 저렴한 비용으로 최신 모델 사용 (Batch API) | [`11_저렴한_비용으로_최신_모델_사용_Batch_API`](11_저렴한_비용으로_최신_모델_사용_Batch_API/) | `batch-api` |
| 12. Redis를 활용한 Semantic Caching | [`12_Redis를_활용한_Semantic_Caching`](12_Redis를_활용한_Semantic_Caching/) | `redis-cache` |
| 13. 하이브리드 검색으로 놓친 문서 찾기 | [`13_하이브리드_검색으로_놓친_문서_찾기`](13_하이브리드_검색으로_놓친_문서_찾기/) | `hybrid-search` |
| 14. Contextual Retrieval을 통한 검색 효율 개선 | [`14_Contextual_Retrieval을_통한_검색_효율_개선`](14_Contextual_Retrieval을_통한_검색_효율_개선/) | `contextual-retrieval` |
| 15. 쉬운 질문을 작은 모델로 routing | [`15_쉬운_질문을_작은_모델로_routing`](15_쉬운_질문을_작은_모델로_routing/) | `model-routing` |
| 16. 온라인 평가를 통한 프롬프트 개선 루프 | [`16_온라인_평가를_통한_프롬프트_개선_루프`](16_온라인_평가를_통한_프롬프트_개선_루프/) | `online-eval` |
| 17. [전체 요약] 우리 서비스엔 어떤 최적화 방식(들)이 제일 적합할까?(업데이트 예정) | 16번 폴더 그대로 | `online-eval` |

섹션 6(멀티 에이전트) 폴더는 강의가 올라갈 때 함께 추가됩니다.

## 맨 위의 코드 — 지금까지의 완성본

이 README 옆의 `server/` · `client/` · `scripts/` · `docker-compose.yml` 같은 파일은 지금까지 올라온 마지막 강의(16강)까지 끝낸 코드입니다. 브랜치 `online-eval`, [`16_온라인_평가를_통한_프롬프트_개선_루프`](16_온라인_평가를_통한_프롬프트_개선_루프/) 폴더와 똑같습니다.

- 완성된 서비스를 먼저 띄워 보고 싶으면 이 맨 위 폴더에서 [16번 폴더의 README](16_온라인_평가를_통한_프롬프트_개선_루프/README.md)의 「시작하기」를 따라 하면 됩니다. 명령은 맨 위 폴더에서 칩니다.
- 강의를 따라가는 중이면 표에서 듣고 있는 강의의 폴더(또는 브랜치)를 씁니다. 맨 위 코드에는 뒤 강의에서 더한 것까지 다 들어 있습니다.
- 새 강의가 올라오면 맨 위 코드도 그 강의의 코드로 바뀝니다.

## 폴더와 브랜치

폴더 안의 파일은 표의 브랜치와 똑같습니다. git으로 받았다면 같은 코드를 브랜치로도 볼 수 있습니다.

```bash
git switch hybrid-search                       # 13강 코드
git diff hybrid-search contextual-retrieval    # 13강 → 14강에서 바뀐 코드
```

## 다른 폴더로 옮길 때

- `.env`, `.venv`, `server/inhouse_collection`(Chroma 데이터)은 폴더마다(맨 위 폴더도) 따로입니다. 새 폴더에서는 그 폴더 README의 「시작하기」를 처음 한 번 따라 합니다. `.env`는 앞 폴더 것을 복사해 와도 됩니다.
- 8강부터는 어느 폴더에서 띄워도 Docker Compose 프로젝트 이름이 `inflearn-agent-deployment`로 같습니다. 그래서 새 폴더에서 띄우면 앞 폴더의 컨테이너가 새 폴더의 것으로 바뀌고, 포트가 겹치지 않습니다. 앱 이미지 이름도 같으니 폴더를 옮긴 뒤 처음 띄울 때는 `--build`를 붙입니다.

```bash
docker compose up -d --build --wait
```

- PostgreSQL의 대화 기록(`chat_history_pgdata` 볼륨)은 폴더끼리 같이 씁니다.
