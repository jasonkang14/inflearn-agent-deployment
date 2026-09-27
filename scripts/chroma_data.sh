#!/usr/bin/env bash
# 5.2 — Chroma 컨테이너에 마운트할 런타임 복사본(data/chroma)을 시드(inhouse_collection)에서 다시 만든다.
# 컨테이너는 기동 시 sqlite/HNSW 파일을 수정하고 9.2/9.3은 쓰기를 하므로, 추적 자산 원본은 절대 직접 마운트하지 않는다.
#   scripts/chroma_data.sh        # 초기화(또는 리셋) 후 docker compose up -d
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "$ROOT/data/chroma"
mkdir -p "$ROOT/data"
cp -R "$ROOT/inhouse_collection" "$ROOT/data/chroma"
echo "data/chroma ← inhouse_collection (사전 구축 26청크 시드)"
