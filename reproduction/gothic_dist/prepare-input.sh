#!/usr/bin/env bash
set -euo pipefail
source "$RUNNER_TEMP/tacl/activate-tacl.sh"
snapshot=ef4801c16a86d9c6917c7586312cc1cd76995352
git fetch --no-tags --depth 1 origin "$snapshot"
git show "$snapshot:reproduction/sources/wulfila-original.zip" > "$RUNNER_TEMP/wulfila-original.zip"
echo "1f6498c8f4e31d984543d4e48e9a448f77f531c823cf98aa6618708428074f73  $RUNNER_TEMP/wulfila-original.zip" | sha256sum --check
export PINNED_WULFILA="$RUNNER_TEMP/wulfila-original.zip"
python - <<'PY'
from pathlib import Path
p=Path("reproduction/prepare_independent_gothic.sh")
s=p.read_text()
needle="fetch https://wulfila.be/gothic/text/data.zip wulfila.zip"
assert s.count(needle)==1
p.write_text(s.replace(needle, 'cp "$PINNED_WULFILA" "$out/raw/wulfila.zip"'))
PY
bash reproduction/prepare_independent_gothic.sh "$RUNNER_TEMP/tacl" "$RUNNER_TEMP/gothic"
cmp reproduction/logs/gothic-reconstruction.json "$RUNNER_TEMP/gothic/independent/provenance.json"
cmp reproduction/logs/gothic-sample.json "$RUNNER_TEMP/gothic/sample/manifest.json"
python - "$RUNNER_TEMP/gothic" <<'PY'
import csv,hashlib,json,shutil,sys
from pathlib import Path
root=Path(sys.argv[1])
ind=root/"independent"
sample=root/"sample"
out=root/"input"
(out/"full").mkdir(parents=True)
corpus=ind/"gothic-pgm.tsv"
m=json.loads((sample/"manifest.json").read_text())
assert hashlib.sha256(corpus.read_bytes()).hexdigest()==m["corpus_sha256"]=="8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
assert hashlib.sha256((ind/"pgm.stems").read_bytes()).hexdigest()=="cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"
with corpus.open(encoding="utf-8",newline="") as stream:
    rows=list(csv.DictReader(stream,delimiter="\t"))
assert len(rows)==m["total_rows"]==47729
assert len({r["sentence_idx"] for r in rows})==m["total_sentences"]==3879
shutil.copyfile(corpus,out/"full"/"train_100pct.tsv")
m.update(train_rows=m["total_rows"],train_sentences=m["total_sentences"],train_fraction=1.0,train_sha256=m["corpus_sha256"],note="Full reconstructed corpus; transductive evaluation, no independent holdout. Previous 90% holdout now included in training.")
m.pop("heldout_sha256",None)
(out/"full"/"manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
for name in ("pgm.stems","provenance.json"):
    shutil.copyfile(ind/name,out/name)
print("GOTHIC_PINNED_INPUT_GATE_PASS",m["train_rows"],m["train_sentences"])
PY
