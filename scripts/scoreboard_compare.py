"""10.2 — 베이스라인 vs 최종을 전 축(비용·p50·TTFT·RPS·정확도·recall)에서 한 화면에.

    uv run python scripts/scoreboard_compare.py [--before "6.2 baseline (sources v2)"] [--after "10.2 final (cold)"] [--extra "10.2 final (warm)"]

⚠️ 같은 정의로 잰 행끼리 비교할 것: 9.1에서 sources 정의가 바뀌었으므로 6.2의 첫 행이 아니라 "(sources v2)" 행이 기준이다.
⚠️ 8.1 이후 hey는 같은 질문을 반복한다 → 캐시를 우회하지 않은 RPS는 **캐시 적중 처리량**이다. 콜드 처리량은 `--hey-bypass-cache`로 잰 행만.
"""

import argparse
import math
import sys

from utils import scoreboard

AXES = [
    ("cost_usd", "비용/요청 (USD)", "down"),
    ("latency_p50_s", "p50 지연 (s)", "down"),
    ("ttft_s", "TTFT (s)", "down"),
    ("rps", "RPS (hey -n 8 -c 4)", "up"),
    ("accuracy", "정확도", "up"),
    ("retrieval_recall", "검색 recall", "up"),
]


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.4f}" if isinstance(v, float) and abs(v) < 1 else f"{v:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="6.2 baseline (sources v2)")
    ap.add_argument("--after", default="10.2 final (cold)")
    ap.add_argument("--extra", nargs="*", default=["10.2 final (warm)"], help="함께 표시할 stage")
    args = ap.parse_args()

    df = scoreboard.load()
    if df.empty:
        print("스코어보드가 비어 있습니다.")
        return 1

    def row_for(stage):
        m = df[df["stage"] == stage]
        if len(m) > 1:  # 같은 stage가 여러 번이면 마지막 측정 — 어느 날 것인지 note로 보여 준다
            print(f"· {stage}: 같은 이름 {len(m)}행 중 마지막을 쓴다 — {str(m.iloc[-1]['note'])[:60]}")
        return m.iloc[-1] if len(m) else None

    before, after = row_for(args.before), row_for(args.after)
    if before is None or after is None:
        print(f"stage를 찾지 못했습니다. 있는 stage: {list(df['stage'].unique())}")
        return 1

    print(f"\n| 축 | Before ({args.before}) | After ({args.after}) | 변화 |")
    print("|---|---|---|---|")
    for key, label, direction in AXES:
        b, a = before.get(key), after.get(key)
        change = "—"
        try:
            if b is not None and a is not None and not math.isnan(float(b)) and not math.isnan(float(a)):
                if float(b) != 0:
                    pct = (float(a) - float(b)) / float(b) * 100
                    good = (pct < 0) if direction == "down" else (pct > 0)
                    change = f"{pct:+.1f}% {'✅' if good else ('⚠️' if abs(pct) > 1 else '=')}"
                elif float(a) == 0:
                    change = "= (둘 다 0)"  # 0 → 0은 변화 없음 — 비율을 낼 수 없다
                else:
                    change = "0 → 양수 (비율 없음)"
        except (TypeError, ValueError):
            pass
        print(f"| {label} | {fmt(b)} | {fmt(a)} | {change} |")

    for st in args.extra:
        r = row_for(st)
        if r is not None:
            print(f"\n{st}: " + " · ".join(f"{k}={fmt(r.get(k))}" for k, _, _ in AXES))
    print("\n전체 스코어보드:")
    print(df.to_string(index=False, max_colwidth=48))
    return 0


if __name__ == "__main__":
    sys.exit(main())
