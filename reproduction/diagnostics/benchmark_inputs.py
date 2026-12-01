"""Recover the pinned benchmark partition and export train/dev labels only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from linear_b_benchmark import SEED, SOURCE_SHA, SPLITS, TARGETS, norm, sha


def targets(field):
    return {norm(item) for item in field.split("|")} - {"", "_"}


def safe_inputs(source):
    if sha(source) != SOURCE_SHA:
        raise ValueError("Unrecognized original corpus SHA256")
    # Reproduce the published component split using opaque equality keys.
    # The unpaired vocabulary is the same closed set seen by the model.
    links = {}
    vocabulary = set()
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            word = norm(row["linear_b"])
            forms = targets(row["greek"])
            if not word or not forms or word in links:
                raise ValueError("Invalid or duplicate source form")
            vocabulary.update(forms)
            links[word] = {hashlib.sha256(y.encode("utf-8")).digest() for y in forms}
    assert len(links) == 919 and len(vocabulary) == 1418
    parent = {word: word for word in links}

    def root(word):
        while parent[word] != word:
            parent[word] = parent[parent[word]]
            word = parent[word]
        return word

    owners = {}
    for word, keys in links.items():
        for key in keys:
            owner = owners.setdefault(key, word)
            parent[root(word)] = root(owner)
    groups = {}
    for word in links:
        groups.setdefault(root(word), []).append(word)

    def order(words):
        signature = "\0".join([str(SEED), *words]).encode("utf-8")
        return -len(words), hashlib.sha256(signature).hexdigest()

    parts = {name: set() for name in SPLITS}
    for words in sorted(map(sorted, groups.values()), key=order):
        gaps = {name: n - len(parts[name]) for name, n in zip(SPLITS, TARGETS)}
        name = max((name for name in SPLITS if gaps[name] >= len(words)), key=gaps.get)
        parts[name].update(words)
    assert tuple(map(len, parts.values())) == TARGETS

    included = {word: split for split in ("train", "dev") for word in parts[split]}
    labels = {"train": {}, "dev": {}}
    # Only parse paired labels for rows assigned to the permitted splits.
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            word = norm(row["linear_b"])
            if word in included:
                labels[included[word]][word] = sorted(targets(row["greek"]))
    return labels, sorted(vocabulary)


def canonical_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    labels, vocabulary = safe_inputs(args.source)
    args.output.write_text(
        json.dumps({"labels": labels, "vocabulary": vocabulary}, ensure_ascii=False),
        encoding="utf-8",
    )
    for split, words in labels.items():
        print(f"{split}: {len(words)} words, paired label SHA256 {canonical_hash(words)}")
    print(f"Unpaired vocabulary: {len(vocabulary)} forms, SHA256 {canonical_hash(vocabulary)}")
