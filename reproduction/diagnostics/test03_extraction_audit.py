"""Audit the existing step-500 extraction run from its archive and dev labels."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from benchmark_inputs import canonical_hash
from linear_b_benchmark import SOURCE_SHA, read_json, sha, write_json

RUN = 46706891147
ARTIFACT = 15520400395
ARCHIVE_HASH = "cfd1f78114d62ae947ba3a44d74ce44043349ff89967c9fa1726858c88c2bded"
CHECKPOINT_COMMIT = "0f6e22fb452f67f083edbbd51f31318167310a16"
KS = (1, 5, 10, 50, 100)


def audit(archive, inputs, structural):
    assert sha(archive) == ARCHIVE_HASH
    with ZipFile(archive) as evidence:
        manifest = json.loads(evidence.read("manifest.json"))
        status = json.loads(evidence.read("source-status.json"))
        native = json.loads(evidence.read("dev-predictions.json"))
        diagnostics = json.loads(evidence.read("diagnostics.json"))
        reported = json.loads(evidence.read("diagnostic-summary.json"))
        native_score = json.loads(evidence.read("dev-score.json"))
        predictions_hash = hashlib.sha256(evidence.read("dev-predictions.json")).hexdigest()
        checkpoint_hash = evidence.read("checkpoint.sha256").decode().split()[0]
        assert evidence.read("source-commit.txt").decode().strip() == CHECKPOINT_COMMIT
    assert manifest["source_sha256"] == SOURCE_SHA
    assert status["completed_steps"] == 500 and status["run_id"] == "46674757422"
    assert predictions_hash == native_score["predictions_sha256"]
    for split in ("train", "dev"):
        assert canonical_hash(inputs["labels"][split]) == manifest["hashes"][f"gold/{split}.json"]
    assert canonical_hash(inputs["vocabulary"]) == manifest["hashes"]["blind/candidate_vocabulary.json"]
    dev = inputs["labels"]["dev"]
    assert set(dev) == set(diagnostics) == set(native) and len(dev) == 92

    counts = Counter()
    native_hits = Counter()
    forced_hits = Counter()
    correct_ranks = []
    uniform_expectation = Counter()
    for word, labels in dev.items():
        row = diagnostics[word]
        prediction = native[word]
        counts["all_gold_pairs"] += len(labels)
        if not row["eligible"]:
            counts[row["reason"]] += 1
            assert prediction == []
            continue
        counts["eligible"] += 1
        ranked = row["reachable"]
        assert len(ranked) == len(set(ranked))
        assert prediction == (ranked[:10] if row["native_selected"] else [])
        counts["any_candidate"] += bool(ranked)
        counts["native_selected"] += row["native_selected"]
        counts["gold_edges"] += len(labels)
        correct = set(labels).intersection(ranked)
        counts["gold_reachable"] += bool(correct)
        counts["gold_unreachable"] += not correct
        counts["reachable_gold_edges"] += len(correct)
        counts["native_rejected_with_reachable_gold"] += bool(correct) and not row["native_selected"]
        counts["gold_pairs_in_rejected_full_spans"] += len(correct) if not row["native_selected"] else 0
        if correct:
            rank = next(i for i, candidate in enumerate(ranked, 1) if candidate in correct)
            correct_ranks.append(rank)
            for k in KS:
                sample = min(k, len(ranked))
                miss = math.comb(len(ranked) - len(correct), sample) / math.comb(len(ranked), sample)
                uniform_expectation[str(k)] += 1 - miss
                forced_hits[str(k)] += rank <= k
                if k <= 10:
                    native_hits[str(k)] += rank <= k and row["native_selected"]

    assert all(counts[name] == value for name, value in reported["counts"].items())
    assert dict(forced_hits) == reported["forced_full_span_hits"]
    assert dict(native_hits) == native_score["hits"]
    assert sum(bool(ranked) for ranked in native.values()) == native_score["attempted"]
    exact = structural["dev"]["coverage"]["2"]
    assert counts["gold_reachable"] == exact["structurally_reachable_words"]
    assert counts["reachable_gold_edges"] == exact["structurally_reachable_pairs"]
    return {
        "run_id": RUN,
        "artifact_id": ARTIFACT,
        "archive_sha256": ARCHIVE_HASH,
        "checkpoint_commit": CHECKPOINT_COMMIT,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": status["completed_steps"],
        "n_dev": len(dev),
        "counts": dict(counts),
        "native_hits": dict(native_hits),
        "native_coverage": native_score["coverage"],
        "forced_hits": dict(forced_hits),
        "forced_accuracy": {k: value / len(dev) for k, value in forced_hits.items()},
        "forced_uniform_among_reachable_accuracy": {k: v / len(dev) for k, v in uniform_expectation.items()},
        "forced_best_gold_ranks": sorted(correct_ranks),
        "forced_mrr_all_ranks": sum(1 / rank for rank in correct_ranks) / len(dev),
        "forced_mrr_at_10": sum(1 / rank for rank in correct_ranks if rank <= 10) / len(dev),
        "native_uniform_baseline": native_score["uniform_without_replacement_baseline"],
        "partition_hashes_match": True,
        "structural_counts_match": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inputs", "structural", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.archive, read_json(args.inputs), read_json(args.structural))
    write_json(args.output, result)
    print(json.dumps(result, sort_keys=True, indent=2))
