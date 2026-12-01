"""Measure structural full-word reachability on the pinned train/dev splits."""

import argparse
import logging
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dev_misc.devlib import initiate
from xib.aligned_corpus.ipa_sequence import IpaSequence

from benchmark_inputs import canonical_hash
from linear_b_adapter import GREEK
from linear_b_benchmark import read_json, write_json

BANDS = (2, 3, 4, 5, None)
MIN_LENGTH, MAX_LENGTH = 2, 20


@lru_cache(maxsize=None)
def reachable(known, lost, band):
    """Boolean counterpart of xib's one2two DP, with the requested band."""
    states = {(i, 0) for i in range(known + 1)}
    for i in range(1, known + 1):
        for j in range(1, lost + 1):
            if band is not None and abs(i - j) > band:
                continue
            if any((i - 1, j - width) in states for width in (0, 1, 2)):
                states.add((i, j))
    return (known, lost) in states


def measure(words, lengths, known_signs):
    delta = Counter()
    source_exclusions = Counter()
    raw_word_bands = Counter()
    bands = {b: Counter(pairs=0, words=0) for b in BANDS}
    pairs = 0
    excluded_target_pairs = 0
    for source, targets in words.items():
        lost = len(tuple(source))  # Orthographic CharSet iterates the glyphs.
        known_lengths = [lengths[y] for y in targets]
        pairs += len(targets)
        delta.update(k - lost for k in known_lengths)
        excluded_target_pairs += sum(not MIN_LENGTH <= k <= MAX_LENGTH for k in known_lengths)
        reasons = []
        if set(source) - known_signs:
            reasons.append("unseen_sign")
        if not MIN_LENGTH <= lost <= MAX_LENGTH:
            reasons.append("source_length")
        source_exclusions.update(reasons)
        source_exclusions["any"] += bool(reasons)
        for band, totals in bands.items():
            raw_word_bands[band] += any(band is None or abs(k - lost) <= band for k in known_lengths)
            eligible = [] if reasons else [
                k for k in known_lengths
                if MIN_LENGTH <= k <= MAX_LENGTH and reachable(k, lost, band)
            ]
            totals["words"] += bool(eligible)
            totals["pairs"] += len(eligible)
    assert pairs == sum(delta.values())
    return {
        "words": len(words),
        "pairs": pairs,
        "known_minus_lost_length_histogram": dict(sorted(delta.items())),
        "source_exclusions_words": dict(source_exclusions),
        "target_exclusions_pairs": excluded_target_pairs,
        "coverage": {
            str(b) if b is not None else "unbounded": {
                "band_only_pairs": sum(v for d, v in delta.items() if b is None or abs(d) <= b),
                "band_only_words": raw_word_bands[b],
                "structurally_reachable_pairs": bands[b]["pairs"],
                "structurally_reachable_words": bands[b]["words"],
            }
            for b in BANDS
        },
    }


def main(args):
    initiate()
    logging.getLogger().setLevel(logging.WARNING)
    data = read_json(args.inputs)
    labels = data["labels"]
    vocabulary = data["vocabulary"]
    assert set(labels) == {"train", "dev"}
    assert [len(labels[name]) for name in ("train", "dev")] == [735, 92]
    assert len(vocabulary) == 1418
    lengths = {
        form: len(IpaSequence("grc", "".join(GREEK[c] for c in form)))
        for form in vocabulary
    }
    known = set("".join(labels["train"]))
    assert all(0x10000 <= ord(c) <= 0x1007F for c in known)
    result = {
        "configuration": {"one2two": True, "min_word_length": MIN_LENGTH, "max_word_length": MAX_LENGTH},
        "input_hashes": {f"gold/{s}.json": canonical_hash(v) for s, v in labels.items()},
        "vocabulary_sha256": canonical_hash(vocabulary),
        "n_greek_forms_with_codepoint_count_different_from_ipa": sum(
            k != len(form) for form, k in lengths.items()
        ),
        "train": measure(labels["train"], lengths, known),
        "dev": measure(labels["dev"], lengths, known),
        "train_dev": measure({**labels["train"], **labels["dev"]}, lengths, known),
    }
    write_json(args.result, result)
    for split in ("train", "dev", "train_dev"):
        row = result[split]
        print(f"{split}: {row['words']} source words, {row['pairs']} labeled pairs")
        print(f"  Distribution, known minus lost: {row['known_minus_lost_length_histogram']}")
        for band, counts in row["coverage"].items():
            print(f"  Band {band}: {counts}")
    print(f"Native IPA length differs from Greek codepoint length on "
          f"{result['n_greek_forms_with_codepoint_count_different_from_ipa']}/{len(vocabulary)} forms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("result", type=Path)
    main(parser.parse_args())
