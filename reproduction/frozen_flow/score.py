"""Verify all twelve frozen artifacts before reading dev answers, then count hits."""
import argparse
import math
from pathlib import Path

from linear_b_benchmark import read_json, sha, write_json
from frozen_flow.protocol import DEMAND, DEV, PROTOCOL, SEEDS, VARIANTS


def verified(root):
    freezes = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            directory = root / f"frozen-{variant}-{seed}"
            manifest = read_json(directory / "freeze.json")
            if (manifest["variant"], manifest["seed"], manifest["step"], manifest["dev_sha256"],
                manifest["protocol"], manifest["summary"]["assigned"]) != (variant, seed, 50, DEV, PROTOCOL, DEMAND):
                raise ValueError("Invalid frozen manifest in " + directory.name)
            for file, key in (("predictions.json", "predictions_sha256"), ("axes.json", "axes_sha256"),
                              ("raw.npy", "raw_sha256"), ("ranks.json", "archived_sha256")):
                if sha(directory / file) != manifest[key]:
                    raise ValueError("Artifact digest mismatch: " + str(directory / file))
            axes, original = read_json(directory / "axes.json"), read_json(directory / "ranks.json")
            if (axes["checkpoint"] != manifest["checkpoint"] or original["checkpoint"] != axes["checkpoint"]
                    or (axes["variant"], axes["seed"], original["step"]) != (variant, seed, 50)):
                raise ValueError("Mixed checkpoint provenance in " + directory.name)
            freezes[directory] = manifest
    if len({m["checkpoint"] for m in freezes.values()}) != len(freezes):
        raise ValueError("Checkpoint reused across replicas")
    return freezes


def first_hit(ranked, targets):
    return next((i for i, word in enumerate(ranked, 1) if word in targets), None)


def full_metrics(rows, gold):
    hits = {k: 0 for k in (1, 5, 10)}
    random_hits = dict.fromkeys(hits, 0.0)
    rr10 = 0.0
    for word, ranked in rows.items():
        if len(set(ranked)) != len(ranked):
            raise ValueError("Repeated spelling in a ranked list")
        rank = first_hit(ranked, gold[word])
        if rank is not None and rank <= 10:
            rr10 += 1.0 / rank
        size, good = len(ranked), len(gold[word].intersection(ranked))
        for k in hits:
            hits[k] += int(rank is not None and rank <= k)
            take = min(k, size)
            random_hits[k] += 1 - math.comb(size - good, take) / math.comb(size, take)
    return dict(n=len(gold), covered=sum(map(bool, rows.values())), hits=hits,
                accuracy={k: v / len(gold) for k, v in hits.items()}, mrr_at_10=rr10 / len(gold),
                random_spelling_order_expected_hits=random_hits)


def evaluate(methods, labels, demand):
    gold = {word: set(answers) for word, answers in labels.items()}
    if any(set(rows) != set(gold) for rows in methods.values()):
        raise ValueError("Prediction rows differ from dev inputs")
    assigned = [w for w in gold if methods["global_flow"][w]]
    if len(assigned) != demand:
        raise ValueError("Wrong coverage for the fixed-demand comparison")
    matched = {}
    correct = {}
    for name, rows in methods.items():
        if any(not rows[w] for w in assigned):
            raise ValueError("Missing matched prediction")
        correct[name] = {w for w in assigned if rows[w][0] in gold[w]}
        n_hits = len(correct[name])
        matched[name] = dict(hits=n_hits, precision_assigned=n_hits / demand,
                             accuracy_if_others_abstain=n_hits / len(gold))
    global_hits = correct["global_flow"]
    paired = {name: dict(global_only=len(global_hits - local), local_only=len(local - global_hits),
                         both=len(global_hits & local), neither=demand-len(global_hits | local))
              for name, local in correct.items() if name != "global_flow"}
    return dict(full={name: full_metrics(methods[name], gold) for name in ("lexical", "expected_edit")},
                assigned=demand, comparison_on_same_words=matched, paired_top1=paired,
                global_ipa_alias_group_hits=sum(bool(gold[w].intersection(methods["global_flow"][w])) for w in assigned))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen", type=Path)
    p.add_argument("--dev", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    manifests = verified(args.frozen)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "freeze-ledger.json", {d.name: m for d, m in manifests.items()})
    if args.dev:
        known_gold_hash = "23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4"
        if sha(args.dev) != known_gold_hash:
            raise ValueError("Unrecognized dev partition")
        labels = read_json(args.dev)
        for path, manifest in manifests.items():
            result = evaluate(read_json(path / "predictions.json"), labels, DEMAND)
            result.update(checkpoint=manifest["checkpoint"], variant=manifest["variant"], seed=manifest["seed"])
            write_json(args.out / (path.name + ".json"), result)
            print(path.name, "matched top-1 hits:", {k: v["hits"] for k, v in result["comparison_on_same_words"].items()})
