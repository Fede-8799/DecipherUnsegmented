"""Prepare deterministic conlang text samples; not a training or decipherment run."""
import argparse
import bz2
import collections
import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

BASE = "https://downloads.tatoeba.org/exports/per_language"
SEED = "83017"

def key(value):
    return hashlib.sha256((SEED + ":" + value).encode("utf-8")).hexdigest()

def fetch(lang, filename, out):
    url = f"{BASE}/{lang}/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "Conlang research pilot (DecipherUnsegmented)"})
    with urllib.request.urlopen(req, timeout=180) as response:
        payload = response.read()
    out[filename] = {"url": url, "sha256": hashlib.sha256(payload).hexdigest(),
                     "bytes": len(payload)}
    return bz2.decompress(payload).decode("utf-8")

def tokens(s):
    return re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", s).casefold(), re.UNICODE)

def sentences(lang, sources):
    unique = {}
    for row in fetch(lang, f"{lang}_sentences.tsv.bz2", sources).splitlines():
        i, code, sentence = row.split("\t", 2)
        assert code == lang
        normalized = " ".join(tokens(sentence))
        if normalized and (normalized not in unique or int(i) < int(unique[normalized][0])):
            unique[normalized] = (i, sentence)
    return sorted(unique.values(), key=lambda r: (key(r[0]), r[0]))

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["epo","qya"], required=True)
    p.add_argument("--reference", choices=["fra","fin","tur"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    sources = {}
    target = sentences(a.target, sources)
    ref = sentences(a.reference, sources)
    n = max(1, len(target)//10)
    sample, holdout = target[:n], target[n:]
    def save(name, rows):
        path = a.out/name
        with path.open("w",encoding="utf-8") as f:
            for i,s in rows:
                f.write(json.dumps({"id":i,"text":s,"tokens":tokens(s)},ensure_ascii=False)+"\n")
        return {"sentences":len(rows),"tokens":sum(len(tokens(s)) for _,s in rows),
                "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    train = save("target_train.jsonl",sample)
    test = save("target_holdout.jsonl",holdout)
    # Independent reference text; no parallel alignments or target glosses used.
    counts = collections.Counter(t for _,s in ref for t in tokens(s))
    candidates = sorted(counts, key=lambda t:(-counts[t],t))[:10000]
    (a.out/"reference_candidates.txt").write_text("\n".join(candidates)+"\n",encoding="utf-8")
    write_json(a.out/"manifest.json",{"phase":"corpus_preflight_only","seed":SEED,
       "target":a.target,"reference":a.reference,"target_total":len(target),
       "requested_fraction":0.1,"realized_sentence_fraction":n/len(target),
       "train":train,"holdout":test,"reference_sentences":len(ref),
       "reference_candidates":len(candidates),"sources":sources,
       "license":"Tatoeba CC BY 2.0 FR (source IDs retained; attribution needed)",
       "limitations":["Quenya Tatoeba includes modern compositions, not a Tolkien-authenticated corpus",
       "orthographic candidates only, not IPA/stems", "no gold word alignments yet",
       "do not report model accuracy from this preflight"]})
    print((a.out/"manifest.json").read_text())

if __name__ == "__main__":
    main()
