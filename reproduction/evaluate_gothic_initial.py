"""Evaluate the pilot's saved initial weights before any SGD update."""
import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from dev_misc.arglib import g, parse_args
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager

from run_gothic_pilot import count_prefix_hits, load_pilot_inputs

def main(args):
    corpus, manifest = load_pilot_inputs(args)
    out = args.out
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg", "FinalPgm", "--data_path", str(corpus), "--vocab_path", str(vocab),
                    "--log_dir", str(out), "--saved_model_path", str(args.checkpoint)]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    set_random_seeds(g.random_seed)
    manager = ExtractManager()
    trainer = manager.trainer
    trainer.temperature = g.init_temperature
    trainer.context_weight = g.context_weight
    trainer.ins_del_cost = g.init_ins_del_cost
    trainer.global_baseline = g.init_baseline + 1e-8
    trainer.model.eval()
    annotate = manager.evaluator._get_annotations_for_batch
    counts = {"gold": 0, 1: 0, 5: 0, 10: 0}

    def checked_annotate(model_ret, batch):
        records = annotate(model_ret, batch)
        count_prefix_hits(records, model_ret.extracted.matches.raw_ll,
                          manager.evaluator.vocab, g.min_word_length, (1, 5, 10), counts)
        return records

    with torch.no_grad(), patch.object(manager.evaluator, "_get_annotations_for_batch", checked_annotate):
        metrics = trainer.evaluate()
    assert 0 < counts["gold"] == int(metrics.prf_exact_content_total_correct.total)
    assert 0 <= counts[1] <= counts[5] <= counts[10] <= counts["gold"]
    report = {
        "stage": "0_0",
        "completed_sgd_steps_in_checkpoint": 0,
        "reference_vocab_size": len(manager.evaluator.vocab),
        "segments": len(manager.evaluator.dl.dataset),
        "sample_sha256": manifest["train_sha256"],
        "vocabulary_sha256": manifest["vocabulary_sha256"],
        "original_evaluator": {key: float(getattr(metrics, f"prf_exact_content_{key}").total)
                               for key in ("precision", "recall", "f1", "matches", "total_pred", "total_correct")},
        "prefix_top_k_diagnostic": {f"A@{k}": {"matches": counts[k], "eligible_gold": counts["gold"],
                                                 "accuracy": counts[k] / counts["gold"]} for k in (1, 5, 10)},
    }
    trainer.metric_writer.close()
    data = json.dumps(report, sort_keys=True, indent=2) + "\n"
    (out / "baseline.json").write_text(data, encoding="utf-8")
    print(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("sample", "vocab", "checkpoint", "out"):
        parser.add_argument(f"--{param}", required=True, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
