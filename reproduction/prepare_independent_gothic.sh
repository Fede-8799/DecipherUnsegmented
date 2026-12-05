#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(realpath "${1:?Pass the installed work directory}")
out=$(realpath -m "${2:?Pass a new output directory}")
source "$work/activate-tacl.sh"
mkdir "$out"
mkdir "$out/raw"
fetch() {
    curl --fail --location --silent --show-error --retry 2 "$1" -o "$out/raw/$2"
}
cp "$root/sources/wulfila-original.zip" "$out/raw/wulfila.zip"
echo "1f6498c8f4e31d984543d4e48e9a448f77f531c823cf98aa6618708428074f73  $out/raw/wulfila.zip" | sha256sum -c -
fetch https://kaikki.org/dictionary/Proto-Germanic/kaikki.org-dictionary-ProtoGermanic.jsonl pgm.jsonl
fetch https://raw.githubusercontent.com/j-luo93/xib/8c75fb524a216b9ac65ec42dde346c03e85e362d/xib/gomorph.py gomorph.py
python "$root/rebuild_gothic_independent.py" --wulfila "$out/raw/wulfila.zip" \
    --wiktionary "$out/raw/pgm.jsonl" --gomorph "$out/raw/gomorph.py" \
    --xib "$work/upstream/xib" --out "$out/independent"
readarray -t hashes < <(python - "$out/independent/provenance.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    hashes = json.load(stream)["outputs"]
print(hashes["gothic-pgm.tsv"])
print(hashes["pgm.stems"])
PY
)
python "$root/prepare_gothic_10pct.py" --corpus "$out/independent/gothic-pgm.tsv" \
    --vocab "$out/independent/pgm.stems" --corpus-sha256 "${hashes[0]}" --vocab-sha256 "${hashes[1]}" \
    --provenance independent_replication --out "$out/sample"
