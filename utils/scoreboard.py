"""스코어보드 — 회차별 비용·지연·정확도를 한 곳에 기록/비교.

이전 강의(최적화)의 스코어보드를 서비스 수준 지표로 확장했다 (6.2):
+ ttft_s (첫 토큰까지 시간, 4장) · rps (동시 부하 처리량, 2.3)

각 회차는 측정 후 `record(...)`로 한 행을 남기고,
10.2에서 `load()` / `plot(...)`으로 베이스라인 대비 개선을 비교한다.
저장 위치는 `datasets/scoreboard.csv` (저장소 루트 기준 — 어느 디렉토리에서 실행해도 같은 파일).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

SCOREBOARD_PATH = str(Path(__file__).resolve().parent.parent / "datasets" / "scoreboard.csv")

# 스코어보드에 기록하는 표준 지표 (없는 값은 비워둠)
FIELDS = [
    "stage",            # 회차 식별자 (예: "6.2 baseline")
    "cost_usd",         # 요청당 평균 비용(USD) — 서비스가 응답에 실어준 값
    "latency_p50_s",    # p50 지연(초) — API 경계(클라이언트 체감)에서 측정
    "ttft_s",           # 첫 토큰까지 시간(초) — 스트리밍 체감 지표 (p50)
    "rps",              # 동시 부하에서의 처리량 (hey -n 8 -c 4)
    "accuracy",         # 최종 답변 정확성 (0~1, LLM-as-judge)
    "retrieval_recall", # 검색 recall (0~1) — 정답 문서가 sources에 있는가
    "note",             # 자유 메모 (측정 조건·플래그)
]


def record(
    stage: str,
    *,
    cost_usd=None,
    latency_p50_s=None,
    ttft_s=None,
    rps=None,
    accuracy=None,
    retrieval_recall=None,
    note="",
    path: str = SCOREBOARD_PATH,
) -> dict:
    """스코어보드 CSV에 한 행을 추가하고, 추가한 행(dict)을 반환한다.

    같은 stage가 이미 있어도 덮어쓰지 않고 행을 추가한다(재측정 이력 보존).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = {
        "stage": stage,
        "cost_usd": cost_usd,
        "latency_p50_s": latency_p50_s,
        "ttft_s": ttft_s,
        "rps": rps,
        "accuracy": accuracy,
        "retrieval_recall": retrieval_recall,
        "note": note,
    }
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def load(path: str = SCOREBOARD_PATH):
    """스코어보드를 pandas DataFrame으로 불러온다."""
    import pandas as pd

    if not os.path.exists(path):
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)


def plot(metric: str = "cost_usd", path: str = SCOREBOARD_PATH):
    """회차별 지표를 막대그래프로 비교한다 (matplotlib)."""
    import matplotlib.pyplot as plt

    df = load(path).dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df["stage"].astype(str), df[metric])
    ax.set_title(f"스코어보드 — {metric}")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return ax
