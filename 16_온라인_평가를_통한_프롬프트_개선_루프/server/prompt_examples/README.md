# 지시문 후보 예시 (online-eval)

`prompt_improve.py propose`가 만드는 후보가 어떤 모양인지 미리 보려고 둔 파일이다. 서비스가 직접 읽지는 않는다.
`server/app/prompts/`(서비스가 `SYSTEM_PROMPT_FILE`로 읽는 곳)에 두지 않은 이유: 그 폴더는 `propose`가 만들고, 다시 찍을 때마다 지운다.

| 파일 | 내용 |
|---|---|
| `v2-rehearsal-1114.txt` | 1~7행 = 지금 하이브리드 지시문(`app/agent.py`의 `HYBRID_SYSTEM_PROMPT`). 8~11행 = 11-14 리허설에서 `propose`가 더한 네 줄. |

`v2-rehearsal-1114.txt`는 실제 `propose` 출력 그대로가 아니다. 11-14 리허설 때 지시문은 FAQ를 먼저 보는 옛 판(8줄, `check_faq`)이었다. 거기에 더해진 네 줄만 지금 지시문 뒤에 붙였다.

이 후보로 서비스를 띄우려면 (저장소 루트에서):

```bash
mkdir -p server/app/prompts && cp server/prompt_examples/v2-rehearsal-1114.txt server/app/prompts/v2.txt
SYSTEM_PROMPT_FILE=v2.txt docker compose up -d --build --wait   # 지시문 파일은 이미지에 들어간다 → --build
```

되돌리기: `rm -r server/app/prompts` → `docker compose up -d --build --wait` (`SYSTEM_PROMPT_FILE` 없이).
