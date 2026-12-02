"""Three blind inferences on a known-vocabulary IPA axis, at fixed weights."""
import argparse
import random
from pathlib import Path

import numpy as np

from linear_b_benchmark import read_json, sha, write_json
from mit2019.flow import distance_matrix, lexical_costs, solve_global_flow
from frozen_flow.protocol import DEMAND, PROTOCOL


def decide(scores, axes, demand, seed):
    words, forms, aliases = (axes[key] for key in ("words", "forms", "aliases"))
    if scores.shape != (len(words), len(forms)) or len(forms) != len(aliases):
        raise ValueError("Invalid matrix axes")
    spellings = [word for group in aliases for word in group]
    if (len(set(words)) != len(words) or len(set(map(tuple, forms))) != len(forms)
            or len(set(spellings)) != len(spellings) or not all(aliases)):
        raise ValueError("Duplicate words/IPA types or ambiguous vocabulary grouping")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Invalid lexical score")
    eligible = np.flatnonzero(np.isfinite(scores).any(axis=1))
    if not 1 <= demand <= min(len(eligible), len(forms)):
        raise ValueError("Demand cannot be met by the eligible axes")
    selected_scores = scores[eligible].astype(np.float64)
    log_probs = selected_scores - np.logaddexp.reduce(selected_scores, axis=1, keepdims=True)
    if not np.allclose(np.exp(log_probs).sum(axis=1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Closed-vocabulary probabilities are not normalized")
    costs = lexical_costs(log_probs, distance_matrix(forms))
    costs[~np.isfinite(selected_scores)] = np.inf
    flow, solver = solve_global_flow(costs, demand, random.Random(seed))

    def expand(order):
        return [form for j in order for form in aliases[j]]

    methods = {name: {word: [] for word in words}
               for name in ("lexical", "expected_edit", "global_flow", "quantized_local")}
    quantized = np.trunc(costs * 100)
    expected_first, lexical_first = [], []
    moved_higher_cost = changed_on_tie = same_lexical = same_edit = 0
    for row, input_index in enumerate(eligible):
        word = words[input_index]
        finite = np.flatnonzero(np.isfinite(costs[row]))
        lexical = finite[np.argsort(-selected_scores[row, finite], kind="stable")]
        edit = finite[np.argsort(costs[row, finite], kind="stable")]
        methods["lexical"][word] = expand(lexical)
        methods["expected_edit"][word] = expand(edit)
        expected_first.append(int(edit[0]))
        lexical_first.append(int(lexical[0]))
        assigned = np.flatnonzero(flow[row])
        if not len(assigned):
            continue
        j = assigned.item()
        k = int(np.argmin(quantized[row]))
        methods["global_flow"][word] = list(aliases[j])
        methods["quantized_local"][word] = list(aliases[k])
        same_lexical += int(j == lexical[0])
        same_edit += int(j == edit[0])
        moved_higher_cost += int(quantized[row, j] > quantized[row, k])
        changed_on_tie += int(j != k and quantized[row, j] == quantized[row, k])
    summary = dict(n=len(words), eligible=len(eligible), assigned=int(flow.sum()), solver=solver,
                   distinct_lexical_top1=len(set(lexical_first)), distinct_edit_top1=len(set(expected_first)),
                   edit_changed_top1=sum(a != b for a, b in zip(lexical_first, expected_first)),
                   assigned_same_lexical=same_lexical, assigned_same_edit=same_edit,
                   assigned_changed_on_quantized_tie=changed_on_tie,
                   assigned_above_quantized_minimum=moved_higher_cost)
    return methods, summary


def freeze(out, archived):
    raw, axes_path = out / "raw.npy", out / "axes.json"
    axes = read_json(axes_path)
    methods, summary = decide(np.load(raw, allow_pickle=False), axes, DEMAND, axes["seed"])
    original = read_json(archived)
    if axes["checkpoint"] != original["checkpoint"] or set(methods["lexical"]) != set(original["full"]):
        raise ValueError("Inconsistent lexical replay provenance")
    replayed = sum(methods["lexical"][w] == r for w, r in original["full"].items())
    if replayed != axes["replay"]["identical_full_lists"]:
        raise ValueError("Score capture and independent IPA expansion disagree")
    ranks = out / "predictions.json"
    write_json(ranks, methods)
    manifest = dict(protocol=PROTOCOL, variant=axes["variant"], seed=axes["seed"],
                    checkpoint=axes["checkpoint"], step=axes["step"], dev_sha256=axes["dev_sha256"],
                    raw_sha256=sha(raw), axes_sha256=sha(axes_path), predictions_sha256=sha(ranks),
                    archived_sha256=sha(archived), replay=axes["replay"], summary=summary)
    write_json(out / "freeze.json", manifest)
    print("Blind summary:", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archived", type=Path)
    args = parser.parse_args()
    freeze(args.out, args.archived)
