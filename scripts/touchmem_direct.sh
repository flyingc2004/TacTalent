#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
if [[ -f .env.touchmem ]]; then
    source .env.touchmem
fi
dry=()
if [[ ${1:-} == --dry-run ]]; then
    dry=(--dry-run)
    shift
fi
if [[ $# != 1 || $1 == all ]]; then
    echo "Usage: bash scripts/touchmem_direct.sh [--dry-run] TASK" >&2
    exit 2
fi
if [[ ${#dry[@]} == 0 ]]; then
    : "${GPU_ID:?Set GPU_ID to an idle physical GPU index}"
    : "${ASTRA_API_KEY:?Set ASTRA_API_KEY}"
    : "${ASTRA_API_ENDPOINT:?Set ASTRA_API_ENDPOINT to an HTTPS Responses URL}"
fi
export ASTRA_STORAGE_ROOT=${ASTRA_STORAGE_ROOT:-"$ROOT/results/touchmem"}
out="$ASTRA_STORAGE_ROOT/direct_$(date -u +%Y%m%dT%H%M%SZ)_$$/$1"
echo "[TouchMemBench] direct task=$1 requests=${TOUCHMEM_MAX_REQUESTS:-2} ${dry[*]:-output=$out}"
exec bash scripts/evaluate.sh --benchmark TouchMemBench --task "$1" --backend direct \
    --seed "${TOUCHMEM_SEED:-1000000}" --max-requests "${TOUCHMEM_MAX_REQUESTS:-2}" \
    --output "$out" "${dry[@]}"
