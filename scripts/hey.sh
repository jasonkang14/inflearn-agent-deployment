#!/usr/bin/env bash
# hey 부하 테스트 래퍼 (2.3 / 6.2 / 10.1)  —  brew install hey jq
#   scripts/hey.sh "질문" [N=8] [C=4] [PATH=/chat] [OUT=파일]
# -t 0: hey 기본 20s 타임아웃 해제 (에이전트 응답은 수 초~수십 초)
# HEY_HEADER: 헤더 하나 더 (10.2: HEY_HEADER="X-Cache-Bypass: 1" — 같은 질문 반복이 캐시 적중 처리량이 되지 않게)
set -u
Q="${1:-연차 휴가는 며칠인가요?}"; N="${2:-8}"; C="${3:-4}"; P="${4:-/chat}"; OUT="${5:-}"
URL="${BASE_URL:-http://localhost:8000}$P"
PAYLOAD=$(jq -cn --arg m "$Q" '{message:$m}')
HDR=(-H 'Content-Type: application/json'); [ -n "${HEY_HEADER:-}" ] && HDR+=(-H "$HEY_HEADER")
RAW=$(hey -n "$N" -c "$C" -t 0 -m POST "${HDR[@]}" -d "$PAYLOAD" "$URL" 2>&1)
if [ -n "$OUT" ]; then { echo "\$ hey -n $N -c $C -t 0 -m POST ${HEY_HEADER:+-H '$HEY_HEADER' }-d '$PAYLOAD' $URL"; echo "$RAW"; } > "$OUT"; fi
RPS=$(echo "$RAW" | awk '/Requests\/sec/ {print $2}')
P50=$(echo "$RAW" | awk '/50%+ in/ {print $3}')
SLOW=$(echo "$RAW" | awk '/Slowest:/ {print $2}')
FAST=$(echo "$RAW" | awk '/Fastest:/ {print $2}')
TOTAL=$(echo "$RAW" | awk '/Total:/ {print $2}')
CODES=$(echo "$RAW" | awk '/^ *\[[0-9][0-9][0-9]\]/ {gsub(/[\[\]]/,"",$1); printf "%s:%s ", $1, $2}')
echo "rps=$RPS p50_s=$P50 fastest_s=$FAST slowest_s=$SLOW total_s=$TOTAL codes=[${CODES% }] n=$N c=$C path=$P"
