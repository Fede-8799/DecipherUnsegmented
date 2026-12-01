"""Probe the native square bijective regularizer on controlled matrices."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from dev_misc.arglib import g
from dev_misc.devlib import initiate
from xib.cfg import reg
from xib.training import manager  # Register the pilot's native arguments.
from xib.training.analyzer import ExtractAnalyzer

MATRICES = (
    ("one_to_one_identity", [[1, 0], [0, 1]], 0.0),
    ("one_to_one_permuted", [[0, 1], [1, 0]], 0.0),
    ("balanced_diffuse", [[0.5, 0.5], [0.5, 0.5]], 0.0),
    ("one_to_two_equal_split", [[0.5, 0.5]], 0.5),
    ("one_to_two_unequal_split", [[0.9, 0.1]], 0.82),
    ("two_to_one_collision", [[1], [1]], 1.0),
    ("two_to_one_with_unused_column", [[1, 0], [1, 0]], 2.0),
    ("two_to_one_redistributed", [[1, 0], [0.5, 0.5]], 0.5),
    ("mixed_relations_balanced", [[0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], 0.0),
    ("uniform_two_rows_four_columns", [[0.25] * 4] * 2, 1.0),
    ("uniform_four_rows_two_columns", [[0.5] * 2] * 4, 2.0),
)


def main(output):
    with tempfile.TemporaryDirectory() as temp:
        sys.argv[1:] = ["--cfg", "FinalPgm", "--log_dir", str(Path(temp) / "native")]
        initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True,
                 random_seed=True, commit_id=True)
    assert g.one2two and g.bij_mode == "square" and not g.use_entropy_reg
    assert g.vowel_weight == 1.0 and g.mean_mode == "char" and g.bij_reg_hyper == 100.0

    batch = SimpleNamespace(lengths=torch.tensor([3, 7]))
    ctc = SimpleNamespace(final_score=torch.zeros(2, names=("batch",)))
    analyzer = ExtractAnalyzer()
    results = []
    for name, values, expected in MATRICES:
        matrix = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        assert torch.allclose(matrix.detach().sum(1), torch.ones(len(values), dtype=torch.float64))
        alignment = SimpleNamespace(known2lost=matrix, variance=None)
        ret = SimpleNamespace(ctc_return=ctc, costs=SimpleNamespace(alignment=alignment))
        metric = analyzer.analyze(ret, batch).bij_reg
        actual = metric.value.item()
        assert math.isclose(actual, expected, abs_tol=1e-12)
        metric.value.backward()
        columns = matrix.detach().sum(dim=0)
        gradient = 2 * (columns - 1)
        assert torch.allclose(matrix.grad, gradient.expand_as(matrix), rtol=0, atol=1e-12)
        rows, cols = matrix.shape
        lower_bound = (rows - cols) ** 2 / cols
        assert actual >= lower_bound - 1e-12
        result = {
            "case": name,
            "matrix_known_to_lost": values,
            "column_sums": columns.tolist(),
            "column_gradient": gradient.tolist(),
            "raw_penalty": actual,
            "row_stochastic_lower_bound": lower_bound,
            "weighted_loss_at_10_source_glyphs": metric.mean.item() * g.bij_reg_hyper,
        }
        print(json.dumps(result, sort_keys=True))
        results.append(result)
    output.write_text(json.dumps({"matrices": results, "bij_mode": g.bij_mode,
                                  "weight_by": g.mean_mode, "loss_multiplier": g.bij_reg_hyper},
                                 sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(results)} native penalty and gradient comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
