"""Blind comparisons for the fixed 50-update campaign. Inputs are expanded artifacts."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from frozen_flow.protocol import DEMAND, DEV, PROTOCOL, SEEDS, VARIANTS
from linear_b_benchmark import read_json, sha, write_json


def hard_rounds(flow, demands, final_demand):
    """Decode the binary round decisions from the published five-round EMA."""
    initial = final_demand / flow.size
    paths = {initial: ()}
    for _ in demands:
        paths = {0.9 * previous + (1.0 - 0.9) * bit: bits + (bit,)
                 for previous, bits in paths.items() for bit in (0, 1)}
    if len(paths) != 2 ** len(demands):
        raise ValueError("Round history is ambiguous")
    values, inverse = np.unique(flow, return_inverse=True)
    if any(value not in paths for value in values):
        raise ValueError("Stored flow contains values outside the five-round codebook")
    patterns = np.array([paths[v] for v in values], dtype=bool)
    rounds, replay, before_last = [], np.full(flow.shape, initial), None
    for col, demand in enumerate(demands):
        hard = patterns[inverse.reshape(-1), col].reshape(flow.shape)
        if hard.sum() != demand or (hard.sum(0) > 1).any() or (hard.sum(1) > 1).any():
            raise ValueError("Decoded round violates demand or unit capacity")
        rounds.append(set(zip(*np.nonzero(hard))))
        if col == len(demands) - 1:
            before_last = replay
        replay = 0.9 * replay + (1.0 - 0.9) * hard
    if not np.array_equal(replay, flow):
        raise ValueError("Decoded decisions fail exact forward replay")
    return rounds, before_last


def compare_mode(a, b, eligible):
    both = [w for w in eligible if w in a and w in b]
    same = sum(a[w] == b[w] for w in both)
    by_length = defaultdict(list)
    for w in eligible:
        by_length[len(w)].append(w)
    expected = 0.0
    for words in by_length.values():
        ca = Counter(a[w] for w in words if w in a)
        cb = Counter(b[w] for w in words if w in b)
        expected += sum(n * cb[target] for target, n in ca.items()) / len(words)
    return dict(common_sources=len(both), identical_pairs=same, length_shuffle_expected_pairs=expected)


def training_snapshot(root, name, manifest, prefix):
    import torch
    d = root / (("evidence-" if name == "lag1-74825" else "resume-3-") + name)
    file = d / "checkpoint.pt"
    digest = manifest["checkpoint"]
    if sha(file) != digest or read_json(d / "status.json")["checkpoint_sha256"] != digest:
        raise ValueError("Final checkpoint differs from the freeze manifest")
    saved = torch.load(file, map_location="cpu")
    ident, state = saved["identity"], saved["trainer"]
    schedule, history = state["schedule"], state["history"]
    if ((ident["seed"], schedule["lag_mode"], state["updates"], state["rounds_done"]) !=
            (manifest["seed"], manifest["variant"], 50, 5)):
        raise ValueError("Wrong replica or unfinished training")
    demands = [phase["demand"] for phase in history]
    if (demands, state["flow"].shape) != ([74, 148, 222, 296, 368], (735, 1416)):
        raise ValueError("Wrong training schedule or axes")
    rounds, before_last = hard_rounds(state["flow"], demands, schedule["final_demand"])
    checked_prefix = None
    if prefix and name == "lag2-74825":
        file = prefix / "checkpoint.pt"
        checked_prefix = sha(file)
        if checked_prefix != read_json(prefix / "status.json")["checkpoint_sha256"]:
            raise ValueError("Damaged intermediate checkpoint")
        earlier = torch.load(file, map_location="cpu")
        if (earlier["identity"] != ident or earlier["trainer"]["schedule"] != schedule
                or earlier["trainer"]["updates"] != 47 or earlier["trainer"]["rounds_done"] != 4
                or not np.array_equal(earlier["trainer"]["flow"], before_last)):
            raise ValueError("Independent round-four snapshot differs")
    previous, last = rounds[-2:]
    metrics = dict(common_r4_r5=len({i for i, j in previous} & {i for i, j in last}),
                   identical_r4_r5=len(previous & last), demands=demands,
                   supplements=[h["supplemented"] for h in history],
                   unions=[h["candidate_union"] for h in history],
                   full_graph_fallback=[h["full_graph_fallback"] for h in history],
                   prefix_checkpoint=checked_prefix)
    return metrics


def audit(root, prefix=None):
    first, info, pairs, consensus = {}, {}, {}, {}
    eligible = None
    for f in sorted(root.glob("frozen-*/freeze.json")):
        m = read_json(f)
        name = f"{m['variant']}-{m['seed']}"
        if (f.parent.name != "frozen-" + name or m["variant"] not in VARIANTS or m["seed"] not in SEEDS
                or (m["step"], m["protocol"], m["dev_sha256"]) != (50, PROTOCOL, DEV)):
            raise ValueError("Unexpected freeze identity")
        prediction, axes_path = f.parent / "predictions.json", f.parent / "axes.json"
        if sha(prediction) != m["predictions_sha256"] or sha(axes_path) != m["axes_sha256"]:
            raise ValueError("Changed predictions or axes")
        axes = read_json(axes_path)
        if (axes["checkpoint"], axes["dev_sha256"], axes["variant"], axes["seed"]) != (
                m["checkpoint"], DEV, m["variant"], m["seed"]):
            raise ValueError("Prediction axes belong to another replica")
        rows = read_json(prediction)
        if any(set(by_word) != set(axes["words"]) for by_word in rows.values()):
            raise ValueError("Dev rows differ from the frozen axes")
        key = (m["variant"], m["seed"])
        top = {mode: {w: opts[0] for w, opts in rows[mode].items() if opts}
               for mode in ("lexical", "expected_edit", "global_flow")}
        support = set(top["lexical"])
        if (set(top["expected_edit"]) != support or not set(top["global_flow"]) <= support
                or len(rows["lexical"]) != 92 or len(support) != 91 or len(top["global_flow"]) != DEMAND
                or (eligible is not None and eligible != support)):
            raise ValueError("Incompatible dev support or demand")
        eligible = support
        first[key] = top
        archive = f.parent / "ranks.json"
        if sha(archive) != m["archived_sha256"]:
            raise ValueError("Changed original blind ranking")
        original = read_json(archive)
        if original["checkpoint"] != m["checkpoint"] or set(original["native"]) != set(axes["words"]):
            raise ValueError("Original rankings have a different checkpoint or dev axis")
        info[name] = dict(checkpoint=m["checkpoint"], predictions=m["predictions_sha256"],
                          native_covered=sum(map(bool, original["native"].values())),
                          eligible=len(support), assigned=len(top["global_flow"]),
                          dev_supplement=m["summary"]["solver"]["supplemented"])
        if m["variant"] != "tacl":
            info[name]["training"] = training_snapshot(root, name, m, prefix)
    if not first:
        raise ValueError("No frozen replicas")
    for (v, s), (w, t) in combinations(sorted(first), 2):
        if v == w or s == t:
            a, b = first[v, s], first[w, t]
            pairs[f"{v}-{s}/{w}-{t}"] = {mode: compare_mode(a[mode], b[mode], eligible) for mode in a}
    for variant in sorted({v for v, seed in first}):
        runs = [sets for (v, s), sets in first.items() if v == variant]
        consensus[variant] = {}
        for mode in runs[0]:
            counts = Counter(pair for run in runs for pair in run[mode].items())
            consensus[variant][mode] = dict(replica_count=len(runs), pair_frequency=dict(Counter(counts.values())))
    return dict(replicas=info, comparisons=pairs, consensus=consensus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", type=Path, help="Optional expanded step-47 Lag2 seed 74825 checkpoint")
    args = parser.parse_args()
    write_json(args.out, audit(args.artifacts, args.prefix))
