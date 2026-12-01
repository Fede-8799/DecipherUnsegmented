set -euo pipefail
source reproduction/v2/env.sh
ref="reproduction/linear-b-v2-gate-$GITHUB_RUN_ID"
out="$V2/results"
mkdir -p "$out"
{ nproc; grep -E "MemTotal|SwapTotal" /proc/meminfo; cat /sys/fs/cgroup/memory.max 2>/dev/null || true; } > "$out/runner-memory.txt"
record() {
    git -C "$GITHUB_WORKSPACE" add -f "reproduction/v2/results"
    git -C "$GITHUB_WORKSPACE" commit -m "$1"
    git -C "$GITHUB_WORKSPACE" push origin "HEAD:refs/heads/$ref"
}
git fetch -q --depth 1 origin "$BANDS_COMMIT"
for band in 2 4 5; do
    git show "FETCH_HEAD:reproduction/v2/results/band-$band.json" > "$out/band-$band.json"
done
python - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
rows=[json.loads((p/f"band-{b}.json").read_text()) for b in (2,4,5)]
assert [r["full"]["reachable"] for r in rows]==[12,72,88]
assert rows[0]["native"]["hits"]["10"]==0 and rows[0]["full"]["hits"]["10"]==1
assert all(r["step"]==500 and r["checkpoint"]==rows[0]["checkpoint"] for r in rows)
PY
cd "$RUNNER_TEMP/tacl/xib"
for band in 2 4 5; do
    python "$GITHUB_WORKSPACE/reproduction/diagnostics/test02_native_dp.py" "$out/dp-$band.json" --band "$band" > "$out/dp-$band.log" 2>&1 || { tail -30 "$out/dp-$band.log"; exit 1; }
    record "Verify 294 native DP states and gradients at band $band"
done
python "$GITHUB_WORKSPACE/reproduction/diagnostics/test04_bijective_regularizer.py" "$out/synthetic-bij.json" > "$out/synthetic-bij.log" 2>&1
record "Verify native bijective regularization on synthetic matrices"
export LB_BAND=5 LB_FEATURES=pcvd LB_V2=1
train="$GITHUB_WORKSPACE/reproduction/run_linear_b_pilot.py"
for weight in 100 10 0; do
    export LB_BIJ=$weight
    arm="$RUNNER_TEMP/arm-$weight"
    /usr/bin/time -f '%M' -o "$out/training-rss-kib-$weight.txt" python "$train" --blind "$DATA/blind" --out "$arm/train" --store "$arm/store" --target 10 > "$out/train-$weight.log" 2>&1 || { tail -40 "$out/train-$weight.log"; exit 1; }
    python "$V2/predict.py" "$DATA/blind" "$arm/store/checkpoint.pt" "$arm/eval"
    python "$V2/score.py" "$arm/eval/ranks.json" "$DATA/dev-labels.json" "$out/regularizer-$weight.json"
    gzip -nc "$arm/eval/ranks.json" > "$out/ranks-$weight.json.gz"
    cp "$arm/store/linear-b-status.json" "$out/training-$weight.json"
    record "Measure combined v2 configuration with regularizer $weight at step 10"
done
LB_BIJ=$(python "$V2/select.py" "$out")
export LB_BIJ
python "$train" --blind "$DATA/blind" --out "$RUNNER_TEMP/half" --store "$RUNNER_TEMP/split-store" --target 5 > "$out/split.log" 2>&1
python "$train" --blind "$DATA/blind" --out "$RUNNER_TEMP/restart" --store "$RUNNER_TEMP/split-store" --resume "$RUNNER_TEMP/split-store/checkpoint.pt" --target 10 > "$out/restart.log" 2>&1
python "$GITHUB_WORKSPACE/reproduction/verify_linear_b_resume_gate.py" "$RUNNER_TEMP/arm-$LB_BIJ/store/checkpoint.pt" "$RUNNER_TEMP/split-store/checkpoint.pt" 2>&1 | tee "$out/resume.log"
python - "$out" <<'PY'
import json,os,sys
from pathlib import Path
p=Path(sys.argv[1])
cfg=dict(band=5,features="pcvd",bij=int(os.environ["LB_BIJ"]),threads=4,
         selection_step=10,seed=74823,split_seed=20261201,source_commit=os.environ["GITHUB_SHA"])
(p/"frozen.json").write_text(json.dumps(cfg,indent=2)+"\n")
PY
python "$V2/render_report.py"
record "Freeze v2 configuration after combined smoke and numerical resume validation"
