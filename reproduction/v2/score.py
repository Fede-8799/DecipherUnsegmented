import math
import sys
from pathlib import Path
from linear_b_benchmark import read_json, write_json

rank_path, labels_path, output = map(Path, sys.argv[1:])
data, labels = read_json(rank_path), read_json(labels_path)
n = len(labels)
assert n == 92
result = {k: v for k, v in data.items() if k not in ("native", "full")}
for mode in ("full", "native"):
    predictions = data[mode]
    assert set(labels) == set(predictions)
    hits = {k: 0 for k in (1, 5, 10)}
    baseline = dict.fromkeys(hits, 0.)
    rr10 = expected_rr = 0.0
    rr = covered = reachable = pairs = 0
    for word, targets in labels.items():
        ranked = predictions[word]
        candidates = data["full"][word] if mode == "full" or ranked else []
        assert len(ranked) == len(set(ranked))
        good = set(targets).intersection(candidates)
        pairs += len(good)
        reachable += bool(good)
        covered += bool(ranked)
        rank = next((i for i,y in enumerate(ranked,1) if y in targets), None)
        if mode == "native" and ranked:
            assert ranked == candidates[:10]
            rank = next((i for i,y in enumerate(candidates,1) if y in targets), None)
        rr += 1/rank if rank else 0.
        rr10 += 1/rank if rank and rank <= 10 else 0.
        if good:
            survival = 1.0
            for pos in range(1, len(candidates) - len(good) + 2):
                hazard = len(good) / (len(candidates) - pos + 1)
                expected_rr += survival * hazard / pos
                survival *= 1.0 - hazard
        for k in hits:
            hits[k] += bool(rank and rank <= k)
            take = min(k,len(candidates))
            baseline[k] += 1 - math.comb(len(candidates)-len(good),take)/math.comb(len(candidates),take)
    result[mode] = dict(n=n, covered=covered, reachable=reachable, reachable_pairs=pairs,
                        hits=hits, accuracy={k:v/n for k,v in hits.items()}, mrr=rr/n, mrr_at_10=rr10/n,
                        conditional_random_mrr=expected_rr/n,
                        conditional_random={k:v/n for k,v in baseline.items()})
write_json(output, result)
print(output.read_text())
