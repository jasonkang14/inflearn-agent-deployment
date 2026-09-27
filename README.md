# AI 에이전트 배포와 최적화 (노트북에서 실서비스까지)

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다.

노트북에서만 돌던 사내 문서 Q&A 에이전트(이전 강의 「에이전트 평가」의 `agents/inhouse_agent.py`)를
회차마다 한 단계씩 여러 사용자가 동시에 쓰는 컨테이너 서비스로 끌고 가고,
그 위에서 비용·속도·정확도를 숫자로 최적화합니다.

> 기획서: [docs/CURRICULUM.md](docs/CURRICULUM.md)

## 시작하기

```bash
uv sync                  # 의존성 설치
cp .env.sample .env      # OPENAI_API_KEY, LANGSMITH_* 입력
scripts/server.sh start  # Part 1: 호스트에서 uvicorn (2.1~4.2)
```

5.2부터는 전체 스택(app + Postgres + Chroma + Redis)을 compose로 띄운다:

```bash
scripts/chroma_data.sh            # 벡터DB 런타임 복사본 준비 (최초 1회 또는 리셋)
docker compose up -d --build      # 코드를 고쳤으면 --build 를 잊지 말 것
open http://localhost:8000
docker compose down               # 세션 기록은 볼륨(pgdata)에 남는다
```

## 회차별 체크포인트

이 저장소는 회차마다 커밋 하나와 태그 하나(`1.1`, `2.1`, … `10.2`)를 남깁니다.
태그는 **그 회차가 끝난 시점**의 코드입니다.

```bash
git tag                  # 회차 목록
git checkout 2.2         # 2.3 회차를 시작하는 상태
git diff 2.2 2.3         # 2.3 회차에서 바뀐 것만 보기
git checkout main        # 최종 상태로 복귀
```
