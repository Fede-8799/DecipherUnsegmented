#!/usr/bin/env bash
set -euo pipefail
if [[ "${GITHUB_RUN_ATTEMPT}" != 1 ]]; then
  echo "Use a new admitted workflow with a verified durable checkpoint for recovery." >&2
  exit 2
fi
repo="$GITHUB_WORKSPACE"
state="$RUNNER_TEMP/gothic-output"
input="$RUNNER_TEMP/gothic-input"
source "$RUNNER_TEMP/tacl/activate-tacl.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export GOTHIC_SPAN_PILOT=1 GOTHIC_SPAN_PILOT_ALPHA=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo/reproduction:$PYTHONPATH"
cd "$RUNNER_TEMP/tacl/xib"
runner="$repo/reproduction/gothic_dist/rank.py"
scope="gothic-${GITHUB_RUN_ATTEMPT}-${GOTHIC_START}-${GOTHIC_END}"
args=(--start "$GOTHIC_START" --end "$GOTHIC_END" --scope "$scope")
inputs=(--sample "$input/full" --vocab "$input/pgm.stems" --initial "$repo/reproduction/gothic_dist/record-initial.json" --core "$repo/reproduction/run_gothic_full_native.py")
if [[ "$GOTHIC_SMOKE" == true ]]; then args+=(--smoke); fi
mkdir -p "$state"
if [[ "$GOTHIC_RANK" == 0 ]]; then
  python -B "$runner" --rank 0 "${args[@]}" "${inputs[@]}" --output "$state"
  if [[ "$GOTHIC_SMOKE" == true ]]; then
    mkdir -p "$state/serial"
    python -B "$runner" --rank 0 "${args[@]}" "${inputs[@]}" --output "$state/serial" --serial
    python -B "$repo/reproduction/gothic_dist/compare.py" smoke "$state" "$state/serial"
  fi
else
  python -B "$runner" --rank "$GOTHIC_RANK" "${args[@]}"
fi
