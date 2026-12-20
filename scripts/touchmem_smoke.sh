#!/usr/bin/env bash
# One fresh Isaac process per task; never start a model or a training collector.
set -euo pipefail
ROOT=$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
if [[ -f .env.touchmem ]]; then
    source .env.touchmem
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export ASTRA_STORAGE_ROOT=${ASTRA_STORAGE_ROOT:-"$ROOT/results/touchmem"}
python_bin=${ASTRA_PYTHON:-python}
usage="Usage: bash scripts/touchmem_smoke.sh [--dry-run] TASK|all"
dry=()
if [[ ${1:-} == --dry-run ]]; then
    dry=(--dry-run)
    shift
fi
if [[ $# != 1 ]]; then
    echo "$usage" >&2
    exit 2
fi
tasks=("$1")
if [[ $1 == all ]]; then
    names=$("$python_bin" -B -c 'from tactalent.benchmarks.touchmembench.profile import TASKS; print(*TASKS, sep="\n")')
    mapfile -t tasks <<< "$names"
fi
if [[ ${#dry[@]} == 0 ]]; then
    : "${GPU_ID:?Set GPU_ID to an idle physical GPU index}"
fi
seed=${TOUCHMEM_SMOKE_SEED:-1000000}
batch="$ASTRA_STORAGE_ROOT/touchmem_$(date -u +%Y%m%dT%H%M%SZ)_$$"
for task in "${tasks[@]}"; do
    echo "[TouchMemBench] task=$task seed=$seed ${dry[*]:-output=$batch/$task}"
    bash scripts/evaluate.sh --benchmark TouchMemBench --task "$task" --seed "$seed" \
        --backend smoke --output "$batch/$task" "${dry[@]}"
done
