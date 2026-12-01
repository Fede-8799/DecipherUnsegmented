"""Exact gradient replay and subprocess integration with the pinned TACL model."""

import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from mit2019.objective import flow_objective, lexical_terms
from mit2019.training import FlowTraining, Schedule


class SyntheticScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.empty((5, 4), dtype=torch.float64))
        self.dropout = nn.Dropout(p=0.2)

    def score_words(self, glyph_ids, lengths, lag_mode):
        scores = self.dropout(self.weights[glyph_ids[:, 0]])
        return lexical_terms(scores, (0.05 + scores).square())


def test_blockwise_gradient_matches_full_autograd_with_dropout():
    trainer = FlowTraining(SyntheticScorer(), torch.arange(5)[:, None], torch.ones(5),
                           [("a",), ("e",), ("i",), ("u",)], Schedule(2, 1, 4, 2, 2, source_chunk_size=2), seed=17)
    torch.manual_seed(22)
    columns = torch.tensor([0, 2, 3])
    flow = torch.from_numpy(trainer.flow[:, columns.numpy()])
    rng = torch.get_rng_state()
    logs, penalties = zip(*trainer._score_blocks())
    loss, _, _ = flow_objective(torch.cat(logs)[:, columns], flow, torch.cat(penalties).sum())
    loss.backward()
    expected_gradient = trainer.model.weights.grad.clone()
    expected_rng = torch.get_rng_state()
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    actual_loss, _, _ = trainer._differentiate_objective(columns, flow)
    torch.testing.assert_close(actual_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(trainer.model.weights.grad, expected_gradient, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def assert_same(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_same(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_same(a, b)
    elif isinstance(actual, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(actual, torch.Tensor):
        assert torch.equal(actual, expected)
    else:
        assert actual == expected


def load_checkpoint(path):
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu")


@pytest.mark.skipif(importlib.util.find_spec("xib") is None, reason="requires pinned TACL runtime")
@pytest.mark.parametrize("threads", [2, 4])
def test_native_train_reset_solver_and_exact_resume(tmp_path, threads):
    blind = tmp_path / "blind"
    blind.mkdir()
    sources = ["𐀀𐀁", "𐀁𐀀", "𐀀𐀀", "𐀁𐀁"]
    candidates = ["αβα", "βαβα", "κασα", "ασα", "βικα"]
    for filename, forms in (("train", sources), ("candidate_vocabulary", candidates)):
        (blind / (filename + ".json")).write_text(json.dumps(forms), encoding="utf-8")
    clean, interrupted = tmp_path / "clean", tmp_path / "interrupted"

    def run(out, *options, fails=None):
        command = [
            sys.executable, "-m", "mit2019.run", "--blind", str(blind), "--out", str(out),
            "--rounds", "2", "--epochs-per-round", "1", "--final-demand", "3", "--increment", "2",
            "--warmup-rounds", "2", "--seed", "17", "--threads", str(threads),
            "--known-batch-size", "3", "--source-chunk-size", "2", *options,
        ]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if fails:
            assert result.returncode != 0 and fails in result.stdout, result.stdout
        else:
            assert result.returncode == 0, result.stdout

    run(clean)
    # These unreadable files must have no effect on the optimizer or its inputs.
    (blind / "dev-labels.json").write_bytes(b"\x00NOT VALID JSON")
    (blind / "test-labels.json").write_bytes(b"\x00NOT VALID JSON")
    run(interrupted, "--until-update", "1")
    checkpoint = interrupted / "checkpoint.pt"
    partial = load_checkpoint(checkpoint)["trainer"]
    assert partial["updates"] == 1 and partial["epochs_done"] == 0 and len(partial["pending_batches"]) == 1
    run(interrupted, "--resume", "--until-update", "3")
    after_reset = load_checkpoint(checkpoint)["trainer"]
    assert after_reset["rounds_done"] == 1 and after_reset["updates"] == 3
    assert all(int(state["step"]) == 1 for state in after_reset["optimizer"]["state"].values())
    run(interrupted, "--resume")
    finished = load_checkpoint(checkpoint)
    assert_same(finished, load_checkpoint(clean / "checkpoint.pt"))
    history = finished["trainer"]["history"]
    assert [(row["demand"], row["use_edit"]) for row in history] == [(2, False), (3, True)]
    assert finished["trainer"]["updates"] == 4
    status = json.loads((interrupted / "status.json").read_text())
    assert status["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if threads == 2:
        (blind / "train.json").write_text(json.dumps(sources[::-1]), encoding="utf-8")
        run(interrupted, "--resume", fails="identity, code or inputs do not match")
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == status["checkpoint_sha256"]


@pytest.mark.skipif(importlib.util.find_spec("xib") is None, reason="requires pinned TACL runtime")
def test_native_segmentation_uses_same_whole_word_scores(tmp_path):
    code = """
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from mit2019.run import build_model
out = Path(sys.argv[1])
sources = ["𐀀𐀁", "𐀁𐀀"]
model, glyphs, lengths, forms, _ = build_model(
    SimpleNamespace(out=out, band=20, threads=2, seed=17, edit_penalty=3.5, norm_ratio=0.2),
    sources, ["αβα", "βαβα", "ασα"])
model.eval()
batch = SimpleNamespace(known_vocab=model.vocab, unit_id_seqs=glyphs.rename("batch", "length"),
                        lengths=lengths.rename("batch"), sentences=None)
with torch.no_grad():
    full = model(batch)
    lexical = model.score_words(glyphs, lengths, "off")
    raw = full.extracted.matches.raw_ll.rename(None)[:, 0, 1]
    torch.testing.assert_close(lexical.log_probs, raw.log_softmax(dim=1), rtol=0, atol=0)
    assert torch.isfinite(full.ctc_return.final_score.rename(None)).all()
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
    assert result.returncode == 0, result.stdout
