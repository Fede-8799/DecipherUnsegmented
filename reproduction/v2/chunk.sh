set -euo pipefail
source reproduction/v2/env.sh
git fetch -q --depth 1 origin "refs/heads/reproduction/linear-b-v2-gate-$GITHUB_RUN_ID"
git show FETCH_HEAD:reproduction/v2/results/frozen.json > "$RUNNER_TEMP/frozen.json"
export LB_BAND=5 LB_FEATURES=pcvd LB_V2=1
LB_BIJ=$(python -c 'import json,os; c=json.load(open(os.environ["RUNNER_TEMP"]+"/frozen.json")); assert c["source_commit"]==os.environ["GITHUB_SHA"] and (c["band"],c["features"],c["threads"])==(5,"pcvd",4); print(c["bij"])')
export LB_BIJ
ref="reproduction/linear-b-v2-checkpoints-$GITHUB_RUN_ID"
store="$RUNNER_TEMP/checkpoints"
args=()
if git ls-remote --exit-code origin "refs/heads/$ref"; then
    git fetch -q --depth 1 origin "refs/heads/$ref"
    git worktree add -q --detach "$store" FETCH_HEAD
    args+=(--resume "$store/checkpoint.pt")
    step=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_steps"])' "$store/linear-b-status.json")
    if ((step > TARGET)); then test -s "$store/dev/step-$TARGET.json"; exit 0; fi
else
    test "$?" = 2
    test "$TARGET" = 100
    git worktree add -q --detach "$store" HEAD
fi
cd "$RUNNER_TEMP/tacl/xib"
python "$GITHUB_WORKSPACE/reproduction/run_linear_b_pilot.py" --blind "$DATA/blind" --out "$RUNNER_TEMP/train" --store "$store" --target "$TARGET" --publish "${args[@]}"
mkdir -p "$store/dev"
if ! test -s "$store/dev/step-$TARGET.json"; then
    pred="$RUNNER_TEMP/pred"
    python "$V2/predict.py" "$DATA/blind" "$store/checkpoint.pt" "$pred"
    python "$V2/score.py" "$pred/ranks.json" "$DATA/dev-labels.json" "$store/dev/step-$TARGET.json"
    gzip -nc "$pred/ranks.json" > "$store/dev/ranks-$TARGET.json.gz"
    cp "$RUNNER_TEMP/frozen.json" "$store/dev/frozen.json"
    git -C "$store" add dev/
    git -C "$store" commit -m "Record native and lexical dev metrics at step $TARGET"
    git -C "$store" push origin "HEAD:refs/heads/$ref"
fi
