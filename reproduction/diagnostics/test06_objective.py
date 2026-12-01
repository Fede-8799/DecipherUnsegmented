"""Counterexamples linking the native training objective and correct ranking."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn
from dev_misc.arglib import g
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from xib.cfg import reg
from xib.model.extract_model import Alignment, Costs, Extracted, ExtractModelV2, Matches
from xib.model.log_tensor import LogTensor
from xib.model.span_proposer import SpanBias
from xib.training import manager  # Register the pilot's native arguments.
from xib.training.analyzer import ExtractAnalyzer
from xib.training.trainer import ExtractTrainer

CASES = (
    ("correct_balanced", (0.60, 0.15), ((0.9, 0.1), (0.1, 0.9))),
    ("wrong_permutation", (0.15, 0.60), ((0.1, 0.9), (0.9, 0.1))),
    ("wrong_more_confident", (0.08, 0.90), ((0.1, 0.9), (0.9, 0.1))),
    ("correct_imbalanced", (0.60, 0.15), ((0.9, 0.1), (0.8, 0.2))),
)


class SyntheticMatchModel(ExtractModelV2):
    """Use the native CTC over a prescribed two-candidate matching tensor."""

    def __init__(self, probabilities, alignment):
        nn.Module.__init__(self)
        self.vocab = ("correct", "incorrect")
        self.span_bias = SpanBias()
        self.unit_aligner = nn.Embedding(70, 2)
        self.raw_pair = nn.Parameter(torch.tensor(probabilities).log())
        self.alignment = nn.Parameter(torch.tensor(alignment))

    @property
    def baseline(self):
        return math.log(1e-16)

    def forward(self, batch):
        # Two source positions, a single admissible full span of length two,
        # and two alternatives. Extra span slots carry the native sentinel.
        mask = torch.full((2, self.num_e_tags), -9999.9)
        mask[0, 0] = 0.0
        raw = (mask.unsqueeze(-1) + self.raw_pair).unsqueeze(0)
        raw = raw.rename("batch", "len_s", "len_e", "vocab")
        matches = Matches(raw - math.log(len(self.vocab)), None, raw)
        extraction = Extracted(1, matches, None)
        known_to_lost = self.alignment
        costs = Costs(None, None, Alignment(known_to_lost, known_to_lost.t()))
        return self._prepare_return(batch, extraction, costs, None)


def probe(name, scores, alignment):
    model = SyntheticMatchModel(scores, alignment)
    batch = SimpleNamespace(lengths=torch.tensor([2], names=("batch",)))
    loader = SimpleNamespace(get_next_batch=lambda: batch)
    optimizer = Mock()
    optimizer.zero_grad.side_effect = model.zero_grad
    trainer = SimpleNamespace(
        model=model, analyzer=ExtractAnalyzer(), optimizer=optimizer, metric_writer=Mock(),
        global_step=500, global_baseline=0.0, temperature=0.2, pr_hyper=10.0,
        er=0.875, context_weight=0.0, ins_del_cost=0.875,
        check_interval=100, tracker={"check": SimpleNamespace(value=1)},
    )
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    metrics = ExtractTrainer.train_one_step(trainer, loader)
    optimizer.step.assert_called_once_with()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    model.eval()
    with torch.no_grad():
        ret = model(batch)
    tag = int(ret.ctc_return.final_nodes.max(dim="tag")[1].item())
    best = int(ret.ctc_return.bookkeeper.best_vocab[0, 0, 0].item())
    loss = metrics.total_loss.mean.item() if torch.is_tensor(metrics.total_loss.mean) else metrics.total_loss.mean
    terms = {k: float(getattr(metrics, k).mean)
             for k in ("marginal", "pr_loss", "l_pr_loss", "bij_reg", "posterior_spans", "avg_log_probs")}
    expected = terms["pr_loss"] + terms["l_pr_loss"] + g.bij_reg_hyper * terms["bij_reg"]
    assert math.isclose(loss, expected, abs_tol=1e-5), (loss, expected)
    return {"case": name, "candidate_likelihoods": scores, "known_to_lost_matrix": alignment,
            "loss": loss, "terms": terms, "raw_correct_rank": 1 + (scores[0] < scores[1]),
            "native_full_span_selected": tag == 1,
            "native_top1_correct": tag == 1 and best == 0}


def main(output):
    with tempfile.TemporaryDirectory() as temp:
        sys.argv[1:] = ["--cfg", "FinalPgm", "--log_dir", str(Path(temp) / "native"),
                        "--input_format", "text", "--min_word_length", "2",
                        "--max_word_length", "20", "--accum_gradients", "4"]
        initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True,
                 random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    torch.set_num_threads(1)
    config = {name: getattr(g, name) for name in
              ("main_loss_hyper", "l_pr_hyper", "bij_reg_hyper", "wc_hyper", "mean_mode",
               "use_entropy_reg", "use_feature_aligner", "inference_mode", "pr_mode", "conv_only")}
    assert config == {"main_loss_hyper": 0.0, "l_pr_hyper": 10.0, "bij_reg_hyper": 100.0,
                      "wc_hyper": 0.0, "mean_mode": "char", "use_entropy_reg": False,
                      "use_feature_aligner": False, "inference_mode": "old",
                      "pr_mode": "barrier", "conv_only": False}
    results = [probe(*case) for case in CASES]
    a, b, c, d = results
    for row in results:
        print("PROBE " + json.dumps(row, sort_keys=True))
    assert a["native_top1_correct"] and not b["native_top1_correct"]
    assert all(row["native_full_span_selected"] for row in results)
    assert math.isclose(a["loss"], b["loss"], abs_tol=1e-6)
    assert c["loss"] < a["loss"] and not c["native_top1_correct"]
    assert b["loss"] < d["loss"] and d["native_top1_correct"]
    result = {"configuration": config, "cases": results, "optimizer_updates": 0,
              "matching_scores": "prescribed", "ctc_and_loss": "native"}
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
