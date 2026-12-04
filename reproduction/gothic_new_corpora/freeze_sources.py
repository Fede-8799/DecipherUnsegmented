"""Prepare narrowly scoped, redistributable source snapshots. Python 3.8+."""
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

PRIMARY = {
    "wulfila.zip": ("https://www.wulfila.be/gothic/text/data.zip", "1f6498c8f4e31d984543d4e48e9a448f77f531c823cf98aa6618708428074f73"),
    "kaikki.jsonl": ("https://kaikki.org/dictionary/Proto-Germanic/kaikki.org-dictionary-ProtoGermanic.jsonl", "2a3ff843821d681bab4d8752a816a2e4a43d1ef3c03b50670a66d11c4868d605"),
    "proiel.xml": ("https://raw.githubusercontent.com/proiel/proiel-treebank/f23108682d1d4d8f50d96014f886cf476811453a/gothic-nt.xml", "13806b7fb2a46b01e1de4fd3062152c2a38989ecf42b0f7909f8a59e241eb0d2"),
}

def sha(b):
    return hashlib.sha256(b).hexdigest()

def zipped(path, content):
    with ZipFile(path, "w") as z:
        for name, data in sorted(content.items()):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, data)

def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def freeze(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, (_, expected) in PRIMARY.items():
        if sha((cache / name).read_bytes()) != expected:
            raise ValueError("Source hash mismatch: " + name)
    with ZipFile(cache / "wulfila.zip") as z:
        selected = {k: z.read(k) for k in ("lemmas.xml", "edition.xml", "tokens.xml")}
    zipped(out / "wulfila-xml.zip", selected)
    data = []
    with (cache / "kaikki.jsonl").open("rb") as f:
        for line_number, raw in enumerate(f, 1):
            entry = json.loads(raw)
            if entry.get("lang_code") != "gem-pro":
                continue
            got = []
            for pos, item in enumerate(entry.get("descendants", [])):
                if item.get("lang_code") == "got":
                    facts = {k:item[k] for k in ("word","roman","sense","raw_tags","tags") if k in item}
                    facts["descendant_index"] = pos
                    got.append(facts)
            if got:
                data.append(dump(dict(line=line_number, raw_line_sha256=sha(raw),
                                      head=entry["word"], descendants=got)))
    zipped(out / "kaikki-relations.zip", {"relations.jsonl": ("\n".join(data)+"\n").encode()})
    zipped(out / "proiel-20180408.zip", {"gothic-nt.xml": (cache / "proiel.xml").read_bytes()})
    report = {"whole_sources": PRIMARY, "wulfila_members": {k:sha(v) for k,v in selected.items()},
              "snapshots": {p.name:sha(p.read_bytes()) for p in out.glob("*.zip")}}
    (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")

if __name__ == "__main__":
    import argparse
    import urllib.request
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        args.cache.mkdir(parents=True, exist_ok=True)
        for name, (url, expected) in PRIMARY.items():
            target = args.cache/name
            if not target.exists():
                with urllib.request.urlopen(url, timeout=120) as source:
                    data = source.read()
                if sha(data) != expected:
                    raise SystemExit("Mutable endpoint changed. Use the frozen snapshot: "+name)
                target.write_bytes(data)
    freeze(args.cache, args.output)
