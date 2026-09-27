"""8.1 — 시맨틱 캐시 임계값 스윕: 적중률 vs 오적중률. (임베딩만 쓰므로 LLM 비용 없음)

datasets/paraphrases.csv 의 세 열: base_question(캐시에 들어 있다고 가정) · paraphrase(적중해야 함) · near_miss(오적중 금지 —
비슷하게 들리지만 답이 다른 질문). 임계값마다 "적중 / 오적중 / 놓침"을 센다.

    uv run python scripts/cache_sweep.py [--thresholds 0.80 0.85 0.90 0.95]

결론을 미리 알려주면: 이 코퍼스에서는 **균형점이 존재하지 않는다** — "해외 출장 식비"↔"국내 출장 식비"(0.887)가
정상 패러프레이즈의 최고 유사도(0.883)보다 높다. 임계값 조절이 아니라 캐시 적용 범위를 좁혀야 한다.
"""

import argparse
import sys

import pandas as pd
from dotenv import load_dotenv

from app.config import ROOT, get_settings

load_dotenv(ROOT / ".env")

from langchain_openai import OpenAIEmbeddings  # noqa: E402

from app.caching import cosine  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.80, 0.85, 0.90, 0.95])
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "datasets" / "paraphrases.csv")
    emb = OpenAIEmbeddings(model=get_settings().embedding_model)
    base = emb.embed_documents(df["base_question"].tolist())
    para = emb.embed_documents(df["paraphrase"].tolist())
    near = emb.embed_documents(df["near_miss"].tolist())

    def best(vec):  # 캐시에 base 질문들이 들어 있다고 보고, 질의의 최고 유사도 항목을 찾는다
        scores = [cosine(vec, b) for b in base]
        i = max(range(len(scores)), key=lambda k: scores[k])
        return i, scores[i]

    para_best = [best(v) for v in para]
    near_best = [best(v) for v in near]

    print("질의별 최고 유사도")
    print(f"{'패러프레이즈(적중 기대)':<34} {'sim':>6}   {'유사질문(오적중 금지)':<34} {'sim':>6}")
    for i in range(len(df)):
        pi, ps = para_best[i]
        ni, ns = near_best[i]
        mark = "" if pi == i else "  ←다른 항목과 매칭"
        print(f"{df['paraphrase'][i][:32]:<34} {ps:>6.3f}   {df['near_miss'][i][:32]:<34} {ns:>6.3f}{mark}")

    print(f"\n{'임계값':>7} {'적중(정답 매칭)':>14} {'오적중':>8} {'놓침':>6}   판정")
    for t in args.thresholds:
        hit = sum(1 for i, (pi, ps) in enumerate(para_best) if ps >= t and pi == i)
        wrong_para = sum(1 for i, (pi, ps) in enumerate(para_best) if ps >= t and pi != i)
        false_hit = sum(1 for _, s in near_best if s >= t)
        miss = len(df) - hit - wrong_para
        bad = false_hit + wrong_para
        verdict = "✓ 균형" if bad == 0 and hit >= len(df) * 0.6 else ("오적중 발생" if bad else "보수적(놓침 많음)")
        print(f"{t:>7.2f} {hit:>10}/{len(df)} {bad:>8} {miss:>6}   {verdict}")
    max_para = max(s for _, s in para_best)
    max_near = max(s for _, s in near_best)
    print(f"\n정상 패러프레이즈 최고 유사도 {max_para:.3f} vs 오적중 후보 최고 유사도 {max_near:.3f}"
          + (" → 어떤 임계값도 둘을 가르지 못한다 (균형점 없음)" if max_near >= max_para else " → 그 사이가 균형 구간"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
