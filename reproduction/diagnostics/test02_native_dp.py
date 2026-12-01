"""Check the unmodified TACL matching methods against small independent oracles."""

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from dev_misc.arglib import g, set_argument
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors
from xib.cfg import reg
from xib.model.extract_model import Costs, ExtractModelV2
from xib.training import manager  # Register the pilot's native arguments.


@dataclass
class Case:
    name: str
    greek: str
    glyphs: str
    expected: float
    paired: bool = False
    sub: dict = field(default_factory=dict)
    ins: dict = field(default_factory=dict)
    deletion: dict = field(default_factory=dict)

    def s(self, known, lost):
        return self.sub.get((known, lost), 0.0 if known == lost else 12.0)

    def a(self, known, lost):
        return self.ins.get((known, lost), 12.0)

    def d(self, known):
        return self.deletion.get(known, 3.0)


CASES = (
    Case("alphabetic_identity", "ab", "ab", 0.0),
    Case("alphabetic_insertion", "ab", "acb", 3.0),
    Case("alphabetic_deletion", "acb", "ab", 3.0),
    Case("alphabetic_leading_insertion", "ab", "xab", 3.0),
    Case("explicit_substitution", "ab", "ac", 1.25, sub={("b", "c"): 1.25}),
    Case("first_state_outside_band", "abcde", "ab", 9999.9),
    Case("two_greek_units_one_glyph", "ka", "X", 2.5, True,
         sub={("k", "X"): 0.5}, deletion={"a": 2.0}),
    Case("syllabic_compression_within_band", "kalo", "XY", 7.0, True,
         sub={("k", "X"): 0.5, ("l", "Y"): 0.5}),
    Case("syllabic_compression_outside_band", "kalamo", "XYZ", 9999.9, True,
         sub={("k", "X"): 0.5, ("l", "Y"): 0.5, ("m", "Z"): 0.5}),
    Case("one_greek_unit_two_glyphs", "a", "XY", 1.0, True,
         sub={("a", "X"): 0.25}, ins={("a", "Y"): 0.75}),
    Case("fused_insertion_is_ordered", "a", "XY", 24.0, True,
         sub={("a", "Y"): 0.25}, ins={("a", "X"): 0.75}),
    Case("no_plain_insertion_if_glyphs_exceed_double", "a", "XYZ", 9999.9, True),
    Case("leading_deletion_then_substitution", "ab", "X", 1.75, True,
         sub={("b", "X"): 0.5}, deletion={"a": 1.25}),
)


class NativeMatcher:
    _get_matches = ExtractModelV2._get_matches
    _update_fs = ExtractModelV2._update_fs
    ins_del_cost = 3.0


def native(case):
    alphabet = sorted(set(case.glyphs))
    ids = {symbol: i + 1 for i, symbol in enumerate(alphabet)}
    substitutions = [[case.d(k), *(case.s(k, x) for x in alphabet)] for k in case.greek]
    insertions = [[0.0, *(case.a(k, x) for x in alphabet)] for k in case.greek]
    dimensions = ("vocab", "length", "lost_unit")
    costs = Costs(torch.tensor([substitutions], names=dimensions, requires_grad=True),
                  torch.tensor([insertions], names=dimensions, requires_grad=True), None)
    spans = SimpleNamespace(
        starts=torch.tensor([0], names=("viable",)),
        lengths=torch.tensor([len(case.glyphs)], names=("viable",)),
        unit_id_seqs=torch.tensor([[ids[x] for x in case.glyphs]], names=("viable", "len_w")),
    )
    ret = NativeMatcher()._get_matches(costs, spans, torch.tensor([len(case.greek)]))
    if ret.ll.item() > -9999:
        (ret.ll.sum()).backward()
        grads = [x.grad for x in (costs.sub, costs.ins) if x.grad is not None]
        assert grads and all(torch.isfinite(x.rename(None)).all() for x in grads)
    grid = ret.f.rename(None)[:, :, 0, 0].tolist()
    assert math.isclose(-ret.ll.item(), grid[-1][-1], rel_tol=1e-7, abs_tol=1e-7)
    return grid


def edges(case, i, j):
    """Forward edit graph from prefix (i, j), independent of the native code."""
    if i < len(case.greek):
        known = case.greek[i]
        yield i + 1, j, case.d(known) if case.paired else 3.0
        if j < len(case.glyphs):
            first = case.glyphs[j]
            yield i + 1, j + 1, case.s(known, first)
            if case.paired and j + 1 < len(case.glyphs):
                yield i + 1, j + 2, case.s(known, first) + case.a(known, case.glyphs[j + 1])
    if not case.paired and j < len(case.glyphs):
        yield i, j + 1, 3.0


BAND = 2


def permitted(i, j):
    return i == 0 or j == 0 or abs(i - j) <= BAND


def hard_oracle(case):
    paths = {}

    def walk(i, j, cost):
        paths.setdefault((i, j), []).append(cost)
        for ni, nj, extra in edges(case, i, j):
            if permitted(ni, nj):
                walk(ni, nj, cost + extra)

    walk(0, 0, 0.0)
    return {state: min(costs) for state, costs in paths.items()}


def soft_oracle(case):
    parents = {}
    for i in range(len(case.greek) + 1):
        for j in range(len(case.glyphs) + 1):
            if permitted(i, j):
                for ni, nj, cost in edges(case, i, j):
                    if permitted(ni, nj):
                        parents.setdefault((ni, nj), []).append((i, j, cost))

    @lru_cache(maxsize=None)
    def score(i, j):
        if (i, j) == (0, 0):
            return 0.0
        values = [score(a, b) + cost for a, b, cost in parents.get((i, j), [])]
        values = [value for value in values if math.isfinite(value)]
        if not values:
            return math.inf
        weights = [math.exp(min(values) - value) for value in values]
        return math.fsum(w*v for w, v in zip(weights, values)) / math.fsum(weights)

    return score


def main(output):
    with tempfile.TemporaryDirectory() as temp:
        sys.argv[1:] = ["--cfg", "FinalPgm", "--log_dir", str(Path(temp) / "native")]
        initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True,
                 random_seed=True, commit_id=True)
    patch_named_tensors()
    torch.set_num_threads(1)
    config = {"one2two": g.one2two, "use_softmin": g.use_softmin, "use_new_model": g.use_new_model}
    assert all(config.values()), config
    if BAND != 2:
        set_argument("alignment_band", BAND, _force=True)
    checks = []
    cells = 0
    max_error = 0.0
    max_finite_error = 0.0
    for case in CASES:
        oracle = hard_oracle(case)
        if BAND == 2:
            assert oracle.get((len(case.greek), len(case.glyphs)), 9999.9) == case.expected, case
        score = soft_oracle(case)
        result = {"case": case.name, "one2two": case.paired, "hard_min_expected": oracle.get((len(case.greek), len(case.glyphs)), 9999.9)}
        for soft in (False, True):
            set_argument("one2two", case.paired, _force=True)
            set_argument("use_softmin", soft, _force=True)
            grid = native(case)
            for i, row in enumerate(grid):
                for j, actual in enumerate(row):
                    expected = score(i, j) if soft else oracle.get((i, j), math.inf)
                    if math.isfinite(expected):
                        error = abs(actual - expected)
                        assert error <= 5e-6, (case.name, soft, i, j, actual, expected)
                        max_finite_error = max(max_finite_error, error)
                    else:
                        assert actual == torch.tensor(9999.9).item(), (case.name, soft, i, j, actual)
                        error = abs(actual - 9999.9)
                    max_error = max(max_error, error)
                    cells += 1
            result["softmin" if soft else "hard_min"] = grid[-1][-1]
        print(json.dumps(result, sort_keys=True))
        checks.append(result)

    summary = {"pilot_configuration": config, "cases": checks, "checked_dp_cells": cells,
               "max_absolute_error_float32": max_error,
               "max_absolute_error_reachable_float32": max_finite_error}
    output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(checks)} fixtures, {cells} DP cells, max reachable absolute error {max_finite_error:.9g}, sentinel rounding {max_error:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--band", type=int, choices=(2,4,5), default=2)
    args = parser.parse_args()
    BAND = args.band
    main(args.output)
