"""Post-scoring analysis of which dev hits survive re-ranking, across four seeds."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from frozen_flow.protocol import VARIANTS
from frozen_flow.score import DEV_LABELS_SHA256, verified
from linear_b_benchmark import read_json, sha, write_json


def hit_words(ranked, gold, k):
    return {word for word, guesses in ranked.items() if gold[word].intersection(guesses[:k])}


def length_shuffle_mean(ranked, gold, eligible, k):
    """Exact mean after permuting gold sets among eligible sources of equal length."""
    groups = defaultdict(list)
    for word in sorted(eligible):
        groups[len(word)].append(word)
    mean = 0.0
    for group in groups.values():
        for word in group:
            guesses = set(ranked[word][:k])
            mean += sum(bool(guesses & gold[other]) for other in group) / len(group)
    return mean


def summarize(root, dev_labels):
    manifests = verified(root)
    if sha(dev_labels) != DEV_LABELS_SHA256:
        raise ValueError("Unrecognized dev partition")
    gold = {word: set(targets) for word, targets in read_json(dev_labels).items()}
    result = {}
    for variant in VARIANTS:
        cutoffs = {"lexical": 10, "expected_edit": 10, "global_flow": 1}
        repeats = {mode: Counter() for mode in cutoffs}
        null_means = Counter()
        transitions = Counter()
        for directory, manifest in manifests.items():
            if manifest["variant"] != variant:
                continue
            methods = read_json(directory / "predictions.json")
            if any(ranked.keys() != gold.keys() for ranked in methods.values()):
                raise ValueError("Predictions and labels have different source words")
            eligible = {w for w, guesses in methods["lexical"].items() if guesses}
            hits = {}
            for mode, k in cutoffs.items():
                hits[mode] = hit_words(methods[mode], gold, k)
                repeats[mode].update(hits[mode])
                null_means[mode] += length_shuffle_mean(methods[mode], gold, eligible, k)
            lexical, edit = hits["lexical"], hits["expected_edit"]
            transitions.update(lexical_only=len(lexical - edit), both=len(lexical & edit),
                               expected_edit_only=len(edit - lexical))
        result[variant] = {
            "top10_lexical_to_edit": dict(transitions),
            "distinct_correct_source_words": {mode: len(count) for mode, count in repeats.items()},
            "correct_word_seed_observations": {mode: sum(count.values()) for mode, count in repeats.items()},
            "length_shuffle_expected_observations": dict(null_means),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("dev_labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.frozen, args.dev_labels))
