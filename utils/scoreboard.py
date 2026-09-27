"""최적화 스코어보드 — 회차별 비용·지연·정확도를 한 곳에 기록/비교.

각 회차는 측정 후 `record(...)`로 한 행을 남기고(6.2부터),
10.2에서 `load()` / `plot(...)`으로 baseline 대비 개선을 비교합니다.
저장 위치는 `datasets/scoreboard.csv` (gitignore 대상 아님 — 강의 중 누적).
"""

from __future__ import annotations

import os
import csv

SCOREBOARD_PATH = os.path.join("datasets", "scoreboard.csv")

# 스코어보드에 기록하는 표준 지표 (없는 값은 비워둠)
FIELDS = [
    "stage",            # 회차 식별자 (예: "6.2 baseline", "7.1 prompt-cache")
    "cost_usd",         # 요청당 평균 비용(USD)
    "latency_p50_s",    # p50 지연(초)
    "accuracy",         # 최종 답변 정확성 (0~1 또는 0~5)
    "retrieval_recall", # 검색 recall@k (0~1)
    "note",             # 자유 메모
]


def record(stage: str, *, cost_usd=None, latency_p50_s=None, accuracy=None,
           retrieval_recall=None, note="", path: str = SCOREBOARD_PATH) -> dict:
    """스코어보드 CSV에 한 행을 추가하고, 추가한 행(dict)을 반환합니다.

    같은 stage가 이미 있으면 덮어쓰지 않고 행을 추가합니다(재측정 이력 보존).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = {
        "stage": stage,
        "cost_usd": cost_usd,
        "latency_p50_s": latency_p50_s,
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
    """스코어보드를 pandas DataFrame으로 불러옵니다."""
    import pandas as pd

    if not os.path.exists(path):
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)


def plot(metric: str = "cost_usd", path: str = SCOREBOARD_PATH):
    """회차별 지표를 막대그래프로 비교합니다 (matplotlib)."""
    import matplotlib.pyplot as plt

    df = load(path).dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df["stage"].astype(str), df[metric])
    ax.set_title(f"스코어보드 — {metric}")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return ax
