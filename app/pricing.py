"""요청당 비용 계산 (2.1~) — 모델별 단가표.

usage 콜백이 모아준 모델별 토큰 사용량을 실제 청구액(USD)으로 바꾼다.
OpenAI 자동 프롬프트 캐싱이 적중한 입력 토큰(cache_read)은 75% 할인된다 —
7.1에서 이 숫자가 움직이는 것을 확인한다.
"""

# (입력 단가, 출력 단가) USD per token · cached 입력은 입력 단가의 25%
PRICE: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.4 / 1e6, 1.6 / 1e6),
    "gpt-4.1": (2.0 / 1e6, 8.0 / 1e6),
}
CACHED_INPUT_FACTOR = 0.25


def cost_usd(usage_metadata: dict) -> float:
    """UsageMetadataCallbackHandler.usage_metadata → 요청 비용(USD).

    모델 키는 'gpt-4.1-2025-04-14'처럼 날짜가 붙어 오므로 prefix로 매칭한다.
    ('gpt-4.1-mini'를 'gpt-4.1'보다 먼저 검사해야 한다 — prefix가 겹친다)
    """
    total = 0.0
    for model, usage in usage_metadata.items():
        for prefix in sorted(PRICE, key=len, reverse=True):
            if model.startswith(prefix):
                input_price, output_price = PRICE[prefix]
                inp = usage.get("input_tokens", 0)
                out = usage.get("output_tokens", 0)
                cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
                total += (inp - cached) * input_price
                total += cached * input_price * CACHED_INPUT_FACTOR
                total += out * output_price
                break
    return round(total, 6)
