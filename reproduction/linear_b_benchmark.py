"""Blind lexical benchmark for Linear B. Standard-library only; no trainer imports."""
import argparse
import csv
import hashlib
import json
import math
import unicodedata
from pathlib import Path

SEED = 20261201
SOURCE_SHA = "0e8099cd9f02c36fc14599d9bc12836489816c0b1d17f471e723b98c978b10fa"
SPLITS = ("train", "dev", "test")
TARGETS = (735, 92, 92)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(x):
    return unicodedata.normalize("NFC", x.strip())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(source, out):
    if sha(source) != SOURCE_SHA:
        raise ValueError("Unrecognized corpus SHA256")
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    gold = {}
    for row in rows:
        x = norm(row["linear_b"])
        ys = sorted({norm(y) for y in row["greek"].split("|")} - {"", "_"})
        if not x or not ys or x in gold:
            raise ValueError("Invalid or duplicate source")
        gold[x] = ys
    assert len(gold) == 919
    vocab = sorted({y for ys in gold.values() for y in ys})
    assert len(vocab) == 1418
    # Components of sources sharing any exact target stay together.
    parent = {x: x for x in gold}
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for x, ys in gold.items():
        for y in ys:
            if y in owner:
                parent[root(x)] = root(owner[y])
            else:
                owner[y] = x
    groups = {}
    for x in gold:
        groups.setdefault(root(x), []).append(x)
    components = [sorted(v) for v in groups.values()]
    def order(xs):
        return hashlib.sha256((str(SEED) + "\0" + "\0".join(xs)).encode("utf-8")).hexdigest()
    components.sort(key=lambda xs: (-len(xs), order(xs)))
    parts = {k: [] for k in SPLITS}
    for xs in components:
        possible = [k for k, n in zip(SPLITS, TARGETS) if len(parts[k]) + len(xs) <= n]
        if not possible:
            raise ValueError("Cannot balance whole components")
        k = max(possible, key=lambda k: TARGETS[SPLITS.index(k)] - len(parts[k]))
        parts[k].extend(xs)
    sets = [set(parts[k]) for k in SPLITS]
    targets = [{y for x in xs for y in gold[x]} for xs in sets]
    for i in range(3):
        for j in range(i):
            assert not sets[i] & sets[j]
            assert not targets[i] & targets[j]
    assert [len(s) for s in sets] == list(TARGETS)
    all_signs = set("".join(gold))
    assert len(all_signs) == 70
    train_signs = set("".join(parts["train"]))
    out.mkdir(parents=True, exist_ok=False)
    blind = out / "blind"
    labels = out / "gold"
    blind.mkdir()
    labels.mkdir()
    write_json(blind / "candidate_vocabulary.json", vocab)
    stats = {}
    for k in SPLITS:
        inputs = sorted(parts[k])
        write_json(blind / (k + ".json"), inputs)
        write_json(labels / (k + ".json"), {x: gold[x] for x in inputs})
        stats[k] = {"sources": len(inputs), "targets": len({y for x in inputs for y in gold[x]}),
                    "unseen_signs": sorted(set("".join(inputs)) - train_signs)}
    # This inventory is derived from the whole benchmark, so it is explicitly closed-set.
    # An external independent Greek lexicon is required for a stronger open-vocabulary claim.
    manifest = {"seed": SEED, "source_sha256": SOURCE_SHA, "counts": stats,
                "candidate_vocabulary_size": len(vocab), "candidate_scope": "closed_set_gold_derived_unpaired",
                "source_overlap": 0, "exact_target_overlap": 0, "components": len(components),
                "hashes": {str(p.relative_to(out)): sha(p) for p in sorted(out.glob("*/*.json"))}}
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def score(out, split, predictions_path):
    manifest = read_json(out / "manifest.json")
    assert manifest["source_sha256"] == SOURCE_SHA
    for name, digest in manifest["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError("Changed input: " + name)
    gold = read_json(out / "gold" / (split + ".json"))
    inputs = read_json(out / "blind" / (split + ".json"))
    vocab = set(read_json(out / "blind" / "candidate_vocabulary.json"))
    pred = read_json(predictions_path)
    if not isinstance(pred, dict) or set(pred) != set(inputs) or set(gold) != set(inputs):
        raise ValueError("Predictions must contain exactly one entry per input, including abstentions")
    hits = {k: 0 for k in (1, 5, 10)}
    rr = 0.0
    attempted = 0
    n = len(inputs)
    for x in inputs:
        ranked = pred[x]
        if not isinstance(ranked, list) or len(ranked) > 10 or any(not isinstance(y, str) for y in ranked):
            raise ValueError("Expected up to ten ranked strings")
        if len(set(ranked)) != len(ranked) or set(ranked) - vocab:
            raise ValueError("Duplicate or out-of-vocabulary prediction")
        attempted += bool(ranked)
        rank = next((i for i, y in enumerate(ranked, 1) if y in gold[x]), None)
        if rank is not None:
            rr += 1 / rank
            for k in hits:
                hits[k] += rank <= k
    baseline = {}
    for k in hits:
        baseline[str(k)] = sum(1 - math.comb(len(vocab)-len(gold[x]), k)/math.comb(len(vocab), k)
                               for x in inputs) / n
    result = {"split": split, "n": n, "attempted": attempted, "coverage": attempted/n,
              "hits": hits, "accuracy": {k: v/n for k, v in hits.items()}, "MRR_at_10": rr/n,
              "uniform_without_replacement_baseline": baseline,
              "candidate_scope": manifest["candidate_scope"], "predictions_sha256": sha(predictions_path)}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.out)
    else:
        score(args.out, args.split, args.predictions)
