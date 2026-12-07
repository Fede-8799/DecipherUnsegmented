#!/usr/bin/env bash
set -euo pipefail
repo="$GITHUB_WORKSPACE"
input="$RUNNER_TEMP/gothic-input"
replica="$RUNNER_TEMP/distributed"
serial="$RUNNER_TEMP/serial"
out="$RUNNER_TEMP/gothic-final"
mkdir -p "$out" "$serial"
gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/15891684292/zip" > "$RUNNER_TEMP/serial.zip"
echo "19a92cf20d3c30ea564c8f53ee3a2a2bd00818ebb201a75c8957687166f75499  $RUNNER_TEMP/serial.zip" | sha256sum --check
python - "$RUNNER_TEMP/serial.zip" "$serial" <<'PY'
from pathlib import Path
import sys,zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    for leaf in ("checkpoint.pt","pilot-status.json"):
        files=[n for n in archive.namelist() if n.rsplit("/",1)[-1]==leaf]
        assert len(files)==1
        (Path(sys.argv[2])/leaf).write_bytes(archive.read(files[0]))
PY
source "$RUNNER_TEMP/tacl/activate-tacl.sh"
export PYTHONPATH="$repo/reproduction:$PYTHONPATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export GOTHIC_SPAN_PILOT=1 GOTHIC_SPAN_PILOT_ALPHA=0 PYTHONDONTWRITEBYTECODE=1
cd "$RUNNER_TEMP/tacl/xib"
python -B "$repo/reproduction/gothic_dist/compare.py" endpoint "$replica" "$serial" "$out"
for side in serial replica; do
  if [[ "$side" == serial ]]; then checkpoint="$serial/checkpoint.pt"; else checkpoint="$replica/checkpoint.pt"; fi
  python -B "$repo/reproduction/gothic_dist/frozen_audit.py" --checkpoint "$checkpoint" \
    --corpus "$input/full/train_100pct.tsv" --vocab "$input/pgm.stems" --output "$out/$side.json"
  python -B "$repo/reproduction/gothic_dist/terminal_gradient.py" --checkpoint "$checkpoint" --corpus "$input/full/train_100pct.tsv" --vocab "$input/pgm.stems" --output "$out/$side-next-gradient.npz"
done
python -B "$repo/reproduction/gothic_dist/terminal_gradient.py" --compare "$out"
rm -- "$out/serial-next-gradient.npz" "$out/replica-next-gradient.npz"
python -B "$repo/reproduction/gothic_dist/frozen_audit.py" --agreement "$out"
rm -- "$out/serial.json" "$out/replica.json"
gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID" --jq '{created_at,run_started_at,updated_at}' > "$out/github-times.json"
