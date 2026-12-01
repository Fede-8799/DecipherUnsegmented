set -euo pipefail
source reproduction/v2/env.sh
ref="reproduction/linear-b-v2-evidence-$GITHUB_RUN_ID"
git fetch -q --depth=1 origin 0f6e22fb452f67f083edbbd51f31318167310a16
git show FETCH_HEAD:checkpoint.pt > "$RUNNER_TEMP/step500.pt"
echo "7c3c5ee6d8281ffb8947ee6b7478810dcf7394b3e44ff14f05319fae9e890738  $RUNNER_TEMP/step500.pt" | sha256sum -c -
for band in 2 4 5; do
    export LB_BAND=$band
    dir="$RUNNER_TEMP/band-$band"
    result="$V2/results/band-$band.json"
    mkdir -p "$V2/results"
    (cd "$RUNNER_TEMP/tacl/xib" && python "$V2/predict.py" "$DATA/blind" "$RUNNER_TEMP/step500.pt" "$dir")
    python "$V2/score.py" "$dir/ranks.json" "$DATA/dev-labels.json" "$result"
    git add "$result"
    git commit -m "Measure frozen step 500 at band $band"
    git push origin "HEAD:refs/heads/$ref"
done
