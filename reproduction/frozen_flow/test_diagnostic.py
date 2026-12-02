import itertools

import numpy as np
import pytest

from frozen_flow.decide import decide
from frozen_flow.score import evaluate, verified


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, source in enumerate(a, 1):
        nxt = [i]
        for j, target in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (source != target)))
        row = nxt
    return row[-1] / (min(len(a), len(b)) + 1)


def test_cost_and_global_objective_against_enumeration():
    forms = [("a",), ("a", "a"), ("a", "b"), ("b", "b")]
    axes = dict(words=["x", "y", "z", "oov"], forms=forms,
                aliases=[["a"], ["aa", "AA"], ["ab"], ["bb"]])
    probs = np.array([[.55, .35, .10, 0], [.6, .15, .25, 0], [0, .33, .36, .31], [0, 0, 0, 0]])
    with np.errstate(divide="ignore"):
        scores = np.log(probs)
    results, report = decide(scores, axes, 3, 17)
    edits = [[sum(p * distance(src, target) for p, src in zip(row, forms)) for target in forms]
             for row in probs[:3]]
    spelling = [a[0] for a in axes["aliases"]]
    assignment = []
    for i, w in enumerate(axes["words"][:3]):
        order = sorted((j for j in range(4) if probs[i, j]), key=lambda j: (edits[i][j], j))
        assert results["expected_edit"][w] == [word for j in order for word in axes["aliases"][j]]
        assignment.append(spelling.index(results["global_flow"][w][0]))
    def cost(cols):
        return sum(int(100 * edits[i][j]) for i, j in enumerate(cols))
    feasible = [cols for cols in itertools.permutations(range(4), 3) if all(probs[i,j] for i,j in enumerate(cols))]
    assert len(set(assignment)) == 3 and cost(assignment) == min(map(cost, feasible))
    assert all(rows["oov"] == [] for rows in results.values())
    assert report["eligible"] == report["assigned"] == 3
    shifted = scores + np.array([9000, -3000, 700, 0])[:, None]
    # Row-wise logit offsets preserve the lexical distribution. Avoid discretization
    # edges for the solver assertion above, and check probabilities via the ranks.
    assert decide(shifted, axes, 3, 17)[0]["expected_edit"] == results["expected_edit"]


def test_scoring_alias_abstention_and_matched_denominators():
    rows = dict(lexical={"x": ["a", "b"], "y": ["a"], "z": []},
                expected_edit={"x": ["b", "a"], "y": ["a"], "z": []},
                global_flow={"x": ["c", "b"], "y": [], "z": []},
                quantized_local={"x": ["b"], "y": [], "z": []})
    out = evaluate(rows, {"x": ["b"], "y": ["a"], "z": ["d"]}, 1)
    assert out["full"]["lexical"]["hits"] == {1: 1, 5: 2, 10: 2}
    assert out["full"]["lexical"]["mrr_at_10"] == .5
    assert out["full"]["expected_edit"]["hits"][1] == 2
    assert out["comparison_on_same_words"]["expected_edit"]["accuracy_if_others_abstain"] == 1/3
    assert out["comparison_on_same_words"]["global_flow"]["hits"] == 0
    assert out["global_ipa_alias_group_hits"] == 1
    assert out["paired_top1"]["expected_edit"]["local_only"] == 1


def test_freeze_gate_rejects_missing_seeds(tmp_path):
    with pytest.raises(FileNotFoundError):
        verified(tmp_path)
