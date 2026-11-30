"""Exercise the pinned FinalPgm entry point with a deliberately artificial fixture."""
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from dev_misc.arglib import g, parse_args
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from xib.cfg import reg
from xib.model.extract_model import ExtractModelV2
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager


def write_fixture(directory, permute_gold):
    directory.mkdir()
    corpus = directory / "synthetic.tsv"
    vocab = directory / "synthetic.stems"
    words = [
        ("pata", "pata", "bada"), ("maka", "maka", "maga"),
        ("tina", "tina", "dina"), ("saba", "saba", "zaba"),
    ]
    with corpus.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("sentence_idx", "word_idx", "lost_token", "lost_lemma",
                         "known_tokens", "known_lemmas", "lost_stems", "known_stems"))
        for sentence, indexes in enumerate(((0, 1), (2, 3, 0), (1, 3, 2, 0))):
            for position, index in enumerate(indexes):
                surface, ipa, ref = words[index]
                if permute_gold:
                    ref = words[(index + 1) % len(words)][2]
                lost = f"got;{surface};{{{ipa}}}"
                known = f"pgm;{ref};{{{ref}}}"
                writer.writerow((sentence, position, lost, lost, known, known,
                                 f"got;0~3@{surface}:{{{ipa}}};{surface}",
                                 f"pgm;0~3@{ref}:{{{ref}}};{ref}"))
    vocab.write_text("".join(f"pgm;0~3@{ref}:{{{ref}}};{ref}\n" for _, _, ref in words),
                     encoding="utf-8")
    return corpus, vocab


def check_forward(model, batch, ret, ins_del_cost):
    """Compare the two original DPs with scalar calculations on one fixture item."""
    sub = ret.costs.sub.detach().rename(None)
    ins = ret.costs.ins.detach().rename(None)
    assert torch.isfinite(sub).all() and torch.isfinite(ins).all()
    torch.testing.assert_close((-sub).exp().sum(-1), torch.ones_like(sub[..., 0]))
    torch.testing.assert_close(ins, sub + ins_del_cost)
    spans = ret.extracted.viable_spans
    known_len = int(model.vocab.vocab_length[0])
    lost_len = int(spans.lengths[0])
    lost_units = spans.unit_id_seqs[0].tolist()
    scores = ret.extracted.matches.f.detach().rename(None)
    dp = {(0, 0): 0.0}
    for i in range(1, known_len + 1):
        dp[i, 0] = dp[i - 1, 0] + float(sub[0, i - 1, 0])
        for j in range(max(1, i - 2), min(lost_len, i + 2) + 1):
            costs = []
            if (i - 1, j) in dp:
                costs.append(dp[i - 1, j] + float(sub[0, i - 1, 0]))
            if (i - 1, j - 1) in dp:
                costs.append(dp[i - 1, j - 1] + float(sub[0, i - 1, lost_units[j - 1]]))
            if (i - 1, j - 2) in dp:
                costs.append(dp[i - 1, j - 2] + float(sub[0, i - 1, lost_units[j - 2]])
                             + float(ins[0, i - 1, lost_units[j - 1]]))
            if costs:
                weights = [math.exp(-cost) for cost in costs]
                dp[i, j] = sum(w * c for w, c in zip(weights, costs)) / sum(weights) if g.use_softmin else min(costs)
                assert math.isclose(float(scores[i, j, 0, 0]), dp[i, j], abs_tol=2e-5)

    ll = ret.extracted.matches.ll.detach().rename(None)[0]
    priors = model.span_bias(True)
    single = model.p_unmatched * math.exp(float(model.span_bias(False)))
    partition = [1.0]
    for end in range(1, int(batch.lengths[0]) + 1):
        total = partition[end - 1] * single
        for length in range(g.min_word_length, min(end, g.max_word_length) + 1):
            start = end - length
            span_probability = float(ll[start, length - g.min_word_length].exp().sum())
            total += partition[start] * span_probability * math.exp(float(priors[length]))
        partition.append(total)
    score = float(ret.ctc_return.final_score[0])
    assert math.isclose(score, math.log(partition[-1]), abs_tol=2e-5)


def main(output, permute_gold):
    output.mkdir()
    corpus, vocab = write_fixture(output / "fixture", permute_gold)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg", "FinalPgm", "--data_path", str(corpus), "--vocab_path", str(vocab),
                    "--log_dir", str(output / "run"), "--num_steps", "1", "--eval_interval", "1"]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True,
             commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    set_random_seeds(g.random_seed)
    assert g.input_format == "text" and g.span_candidates == "all"
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    manager = ExtractManager()
    assert isinstance(manager.model, ExtractModelV2)
    assert manager.model.dim == 700
    assert len(manager.model.vocab) == 4

    # Both wrappers call the original methods. Check gradients before SGD and
    # compare parameters immediately afterwards, without changing training.
    observations = {}
    original_step = torch.optim.SGD.step

    def inspect_step(optimizer, *args, **kwargs):
        parameters = dict(manager.model.named_parameters())
        gradients = {name: parameter.grad for name, parameter in parameters.items()
                     if parameter.grad is not None}
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients.values())
        nonzero = [name for name, grad in gradients.items() if grad.count_nonzero().item()]
        assert "unit_aligner.weight" in nonzero
        assert any(name.startswith("base_embeddings.") for name in nonzero)
        before = {name: parameters[name].detach().clone() for name in nonzero}
        result = original_step(optimizer, *args, **kwargs)
        assert all(torch.isfinite(param).all() for param in parameters.values())
        changed = [name for name in nonzero if not torch.equal(before[name], parameters[name])]
        assert "unit_aligner.weight" in changed
        assert any(name.startswith("base_embeddings.") for name in changed)
        observations["optimizer_steps"] = observations.get("optimizer_steps", 0) + 1
        observations["parameters_with_finite_gradients"] = sorted(gradients)
        observations["changed_parameters"] = sorted(changed)
        return result

    def inspect_forward(model, args, result):
        if model.training:
            with torch.no_grad():
                check_forward(model, args[0], result, manager.trainer.ins_del_cost)
            observations["forward_checks"] = ["character_normalization", "insertion_cost",
                                               "alignment_dp", "segmentation_partition"]

    forward_hook = manager.model.register_forward_hook(inspect_forward)
    original_train_step = manager.trainer.train_one_step
    original_evaluate = manager.evaluator.evaluate

    def inspect_train(loader):
        metrics = original_train_step(loader)
        observations["training"] = {name: float(getattr(metrics, name).mean)
                                    for name in ("marginal", "posterior_spans", "avg_log_probs",
                                                 "bij_reg", "total_loss", "grad_norm")}
        assert all(math.isfinite(value) for value in observations["training"].values())
        values = observations["training"]
        assert 0 <= values["posterior_spans"] <= 1.000001
        expected = (-g.main_loss_hyper * values["marginal"]
                    + manager.trainer.pr_hyper * max(manager.trainer.er - values["posterior_spans"], 0.0)
                    - g.l_pr_hyper * values["avg_log_probs"] + g.bij_reg_hyper * values["bij_reg"])
        assert math.isclose(expected, values["total_loss"], abs_tol=2e-5)
        return metrics

    def inspect_evaluate(stage):
        metrics = original_evaluate(stage)
        predictions = g.log_dir / "predictions" / f"aligned.{stage}.tsv"
        with predictions.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert len(rows) == 3
        assert sorted(row["segmented_content"] for row in rows) == sorted(
            ("pata maka", "tina saba pata", "maka saba tina pata"))
        for row in rows:
            gold = re.findall(r"(\d+)~(\d+)@[^;]+;([^;&]+);\d+~\d+", row["gold"])
            pred = re.findall(r"(\d+)~(\d+)@[^;]+;([^;&]+)", row["predicted"])
            assert len(gold) == len(row["segmented_content"].split())
            assert len(pred) == int(row["num_pred"])
            independent_matches = sum(start == gold_start and int(end) <= int(gold_end)
                                      and ipa == gold_ipa
                                      for start, end, ipa in pred
                                      for gold_start, gold_end, gold_ipa in gold)
            assert independent_matches == int(row["num_exact_content_match"])
        for prefix, pred_col, gold_col, match_col in (
            ("exact_content", "num_pred", "num_gold", "num_exact_content_match"),
            ("positive_exact_content", "num_positive_pred", "num_positive_gold",
             "num_positive_exact_content_match"),
        ):
            pred, gold, matched = (sum(int(row[col]) for row in rows)
                                   for col in (pred_col, gold_col, match_col))
            assert gold == 9
            assert 0 <= matched <= min(pred, gold)
            p = matched / pred if pred else 0.0
            r = matched / gold
            f = 2 * p * r / (p + r) if p + r else 0.0
            for metric, expected in (("total_pred", pred), ("total_correct", gold),
                                     ("matches", matched), ("precision", p),
                                     ("recall", r), ("f1", f)):
                observed = getattr(metrics, f"prf_{prefix}_{metric}").total
                assert math.isclose(float(observed), expected, abs_tol=1e-7)
            observations[prefix] = dict(predicted=pred, gold=gold, matches=matched,
                                        precision=p, recall=r, f1=f)
        observations["evaluation_stage"] = stage
        return metrics

    with patch.object(torch.optim.SGD, "step", inspect_step), \
         patch.object(manager.trainer, "train_one_step", inspect_train), \
         patch.object(manager.evaluator, "evaluate", inspect_evaluate):
        manager.run()
    forward_hook.remove()
    assert len(observations["forward_checks"]) == 4
    assert observations["optimizer_steps"] == 1
    assert observations["evaluation_stage"] == "0_1"
    assert (g.log_dir / "saved.0_1.latest").is_file()
    manager.trainer.metric_writer.close()
    (output / "result.json").write_text(json.dumps(observations, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    print(json.dumps(observations, indent=2, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--permute-gold"):
        raise SystemExit(f"Usage: {sys.argv[0]} OUTPUT_DIRECTORY [--permute-gold]")
    main(Path(sys.argv[1]).resolve(), len(sys.argv) == 3)
