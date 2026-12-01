#!/usr/bin/env bash
set -euo pipefail
target=${1:?Pass the target update}
source reproduction/v2/env.sh

evidence="$GITHUB_WORKSPACE/evidence"
mkdir -p "$evidence"
checkpoint="$evidence/checkpoint.pt"
resume=()

if [[ "$VARIANT" == tacl ]]; then
    export LB_NATIVE_SEED="$SEED" LB_V2=1 LB_BAND=20 LB_FEATURES=pcvd LB_BIJ=100
    if [[ -f "$checkpoint" ]]; then resume=(--resume "$checkpoint"); fi
    cd "$RUNNER_TEMP/tacl/xib"
    python "$GITHUB_WORKSPACE/reproduction/run_linear_b_pilot.py" \
        --blind "$DATA/blind" --out "$RUNNER_TEMP/native-$target" --store "$evidence" \
        --threads 4 --target "$target" "${resume[@]}" 2>&1 | tee "$evidence/updates-$target.log"
    if [[ "$target" == 50 ]]; then
        python "$V2/predict.py" "$DATA/blind" "$checkpoint" "$RUNNER_TEMP/native-ranks"
        cp "$RUNNER_TEMP/native-ranks/ranks.json" "$evidence/ranks.json"
    fi
else
    export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
    if [[ -f "$checkpoint" ]]; then resume=(--resume); fi
    if [[ "$target" != 50 ]]; then resume+=(--until-update "$target"); fi
    python -m mit2019.run --blind "$DATA/blind" --out "$evidence" --threads "$THREADS" \
        --rounds 5 --epochs-per-round 10 --seed "$SEED" --lag "$VARIANT" \
        --final-demand 368 --increment 74 --warmup-rounds 2 "${resume[@]}" \
        2>&1 | tee "$evidence/updates-$target.log"
    if [[ "$target" == 50 ]]; then
        python reproduction/mit2019_campaign.py rank "$DATA/blind" "$checkpoint" "$evidence/ranks.json"
    fi
fi
