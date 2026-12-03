# AI 에이전트 배포와 최적화 (노트북에서 실서비스까지)

인프런 「AI 에이전트 배포와 최적화」 강의의 실습 저장소입니다. 회차마다 브랜치가 있고, 브랜치에는 그 회차까지의 코드만 있습니다. 지금은 `notebook-demo` 브랜치입니다. `main`에는 강의마다 폴더가 하나씩 있고, 폴더 안은 그 강의의 브랜치와 같습니다.

| 브랜치 | 회차 |
|---|---|
| `notebook-demo` | 데모와 서비스의 간극 — 노트북에서만 도는 사내 문서 Q&A 에이전트 |

## 🚀 시작하기

```bash
uv sync                      # 의존성 설치
cp .env.sample .env          # OPENAI_API_KEY, LANGSMITH_API_KEY, LANGSMITH_PROJECT 입력
```

## 📓 노트북

`1.1 데모와 서비스의 간극 - 상태·동시성·장애·패키징.ipynb`를 열고 커널로 `.venv`를 고른 뒤 위에서부터 실행합니다.

## 📂 구조

```
1.1 데모와 서비스의 간극 - 상태·동시성·장애·패키징.ipynb  # notebook-demo 노트북
agents/inhouse_agent.py      # 이전 강의의 에이전트 (노트북 셀 스타일)
documents/                   # 사내 문서 7종
datasets/sampled_golden_dataset.csv   # 골든 데이터셋 14문항
inhouse_collection/          # 사전 구축 Chroma 벡터DB (문서 7종 임베딩)
```
