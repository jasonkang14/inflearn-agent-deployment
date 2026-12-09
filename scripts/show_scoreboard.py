"""스코어보드 csv를 열을 맞춘 표로 본다 (prompt-caching).

저장소 루트에서:
    uv run python scripts/show_scoreboard.py                               # datasets/scoreboard.csv
    uv run python scripts/show_scoreboard.py --base tracing-baseline         # 비용 · 입력 토큰 · p50을 그 줄과 비교한다
    uv run python scripts/show_scoreboard.py data/models.csv               # 시험 삼아 적은 파일도 같은 모양으로

- 파일은 읽기만 한다. `cat`은 숫자 자릿수와 이름 길이가 달라서 열이 어긋난다.
- 기준 줄(--base)은 그 이름의 마지막 줄이다(같은 이름으로 다시 잰 줄이 있으면 최근 것). 안 주면 맨 윗줄이다.
- 터미널보다 긴 note는 가운데를 줄인다(끝의 `N회 정답 …`은 남긴다). 줄이 꺾이면 표가 깨진다. 파이프로 넘기면 줄이지 않는다.
"""

import argparse
import csv
import shutil
import unicodedata
from pathlib import Path

# (csv 열, 제목, 소수 자릿수) — 자릿수를 맞춰야 위아래로 비교가 된다
NUMBERS = [
    ("cost_usd", "비용($)", 6),
    ("input_tokens", "입력 토큰", 0),  # tracing-baseline: 문항 하나가 보낸 입력 토큰 — 이 열이 없는 옛 csv는 빈칸
    ("cached_share", "캐시", 3),  # 그중 캐시에서 읽은 비율
    ("latency_p50_s", "p50(초)", 3),
    ("ttft_s", "첫 글자(초)", 3),
    ("rps", "RPS", 3),
    ("accuracy", "정확도", 4),
    ("retrieval_recall", "recall", 4),
]
COMPARED = {"cost_usd", "input_tokens", "latency_p50_s"}  # 기준 줄과의 차이를 % 로 옆에 붙이는 열


def width(text: str) -> int:
    """터미널에서 차지하는 칸 수. 한글은 두 칸이라 len()으로 맞추면 어긋난다."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, size: int, right: bool) -> str:
    gap = " " * (size - width(text))
    return gap + text if right else text + gap


def number(value: str, digits: int) -> str:
    try:
        return f"{float(value):,.{digits}f}"  # 토큰은 천 단위로 끊는다
    except ValueError:
        return value  # 빈칸(--no-rps의 RPS 등)은 그대로


def fit(note: str, room: int) -> str:
    """note를 room칸에 맞춘다. 끝의 ' | N회 정답 …'은 남기고 그 앞을 줄인다 — 회마다의 정답 수가 비교의 근거라서."""
    if room <= 0 or width(note) <= room:
        return note
    head, sep, tail = note.rpartition(" | ")
    if not sep and "회 정답" in note:
        return note  # note가 회마다의 정답 수뿐이면 자르지 않는다
    if not (sep and "회 정답" in tail):
        head, sep, tail = note, "", ""
    budget = room - width(sep + tail) - 1  # 1 = "…"
    if budget < 1:
        return tail or note
    short = ""
    for ch in head:
        if width(short + ch) > budget:
            break
        short += ch
    return short + "…" + sep + tail


def change(value: str, base: str) -> str:
    try:
        return f"{(float(value) / float(base) - 1) * 100:+.0f}%"
    except (ValueError, ZeroDivisionError):
        return ""


def main(args: argparse.Namespace) -> int:
    with args.csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"{args.csv}에 줄이 없습니다.")
        return 1

    if args.base is None:
        base_index = 0
    else:
        matches = [i for i, row in enumerate(rows) if row["stage"] == args.base]
        if not matches:
            print(f"'{args.base}' 줄이 없습니다. 있는 이름: {', '.join(dict.fromkeys(r['stage'] for r in rows))}")
            return 1
        base_index = matches[-1]
    base = rows[base_index]

    header = ["stage"]
    for key, title, _ in NUMBERS:
        header.append(title)
        if key in COMPARED:
            header.append("차이")
    header.append("note")

    table = []
    for i, row in enumerate(rows):
        cells = [row["stage"]]
        for key, _, digits in NUMBERS:
            cells.append(number(row.get(key) or "", digits))
            if key in COMPARED:
                cells.append("기준" if i == base_index else change(row.get(key) or "", base.get(key) or ""))
        cells.append(row["note"])
        table.append(cells)

    # note는 맨 끝이라 맞추지 않는다. 숫자는 오른쪽, 이름은 왼쪽으로 붙인다
    sizes = [max(width(r[c]) for r in [header, *table]) for c in range(len(header) - 1)]
    room = shutil.get_terminal_size(fallback=(0, 0)).columns - sum(sizes) - 2 * len(sizes)  # 파이프면 0 → 줄이지 않는다
    for r, cells in enumerate([header, *table]):
        line = [pad(cell, sizes[c], right=c > 0) for c, cell in enumerate(cells[:-1])]
        print("  ".join(line + [fit(cells[-1], room)]).rstrip())
        if r == 0:
            print("  ".join("─" * size for size in sizes) + "  " + "─" * 4)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path, default=Path("datasets/scoreboard.csv"))
    parser.add_argument("--base", help='비교할 줄의 이름. 예: tracing-baseline (안 주면 맨 윗줄)')
    raise SystemExit(main(parser.parse_args()))
