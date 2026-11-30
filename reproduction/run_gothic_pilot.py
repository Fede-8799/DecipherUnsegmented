"""Run one published-length FinalPgm base-variant pilot on the independent sample."""
import argparse
import json
import math
import os
import sys
import time
import threading
import resource
from pathlib import Path
from unittest.mock import patch

import torch

from dev_misc.arglib import g, parse_args, show_args
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager


def atomic_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def load_pilot_inputs(args):
    manifest = json.loads((args.sample / "manifest.json").read_text(encoding="utf-8"))
    corpus = args.sample / "train_10pct.tsv"
    from rebuild_gothic_independent import sha256
    if (sha256(corpus) != manifest["train_sha256"]
            or sha256(args.vocab) != manifest["vocabulary_sha256"]
            or manifest["provenance"] != "independent_replication"
            or manifest["seed"] != 20261130):
        raise ValueError("Sample or full reference vocabulary does not match the independent manifest.")
    return corpus, manifest


def count_prefix_hits(records, raw_scores, vocab, min_word_length, top_k, counts):
    """Rank known stems within native decoded spans and score strict gold prefixes."""
    for i, record in enumerate(records):
        candidates = {}
        for prediction in record.pred.segments:
            span, = prediction.single_segments
            idx = span.end - span.start + 1 - min_word_length
            scores = raw_scores[i, span.start, idx].rename(None)
            order = torch.argsort(scores, descending=True, stable=True)[:max(top_k)]
            candidates[span.start] = (span.end, [vocab[j] for j in order.tolist()
                                               if scores[j] > -9999.0])
        for gold in record.gold.segments:
            counts["gold"] += 1
            for k in top_k:
                if any(span.start in candidates
                       and candidates[span.start][0] <= span.end
                       and gold.aligned_contents.intersection(candidates[span.start][1][:k])
                       for span in gold.single_segments):
                    counts[k] += 1


def main(args):
    corpus, manifest = load_pilot_inputs(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg", "FinalPgm", "--data_path", str(corpus), "--vocab_path", str(args.vocab),
                    "--log_dir", str(args.out)]
    sys.argv.extend(["--char_per_batch", "100", "--accum_gradients", "4"])
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    set_random_seeds(g.random_seed)
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert g.num_steps == 3000 and g.num_rounds == 1 and g.inference_mode == "old"
    assert not g.save_model_ret and g.span_candidates == "all"
    assert g.char_per_batch == 100 and g.accum_gradients == 4, "Low-memory override did not take effect"
    print("LOW MEMORY PILOT: char_per_batch=100, accum_gradients=4; not an exact large-batch reproduction", flush=True)
    manager = ExtractManager()
    groups = len(manager.evaluator.dl.dataset)
    assert groups == manifest["train_sentences"]
    reconstruction = json.loads(args.vocab.with_name("provenance.json").read_text(encoding="utf-8"))
    actual_vocab_size = len(manager.model.vocab)
    assert reconstruction["kind"] == manifest["provenance"]
    assert actual_vocab_size == reconstruction["counts"]["vocabulary_unique_ipa_entries"]
    summary = dict(data=manifest, reference_vocab_size=actual_vocab_size,
                   evaluation_scope="same_10pct_transductive", configuration=g.as_dict(),
                   completed_steps=0, evaluations={})
    summary["configuration"] = json.loads(json.dumps(summary["configuration"], default=str))
    summary["variant"] = "low_memory_100x4_native_accumulation"
    summary["note"] = "Nonlinear per-batch reductions and sampling can change gradients relative to 400x1."
    status_path = g.log_dir / "pilot-status.json"
    atomic_json(status_path, summary)

    train_step = manager.trainer.train_one_step
    evaluate = manager.evaluator.evaluate
    annotate = manager.evaluator._get_annotations_for_batch
    top_k = (1, 5, 10)
    counts = dict()

    started = time.monotonic()
    stop_heartbeat = threading.Event()
    def memory_heartbeat():
        while not stop_heartbeat.wait(30):
            values = []
            for name in ("memory.current", "memory.max", "memory.events"):
                try:
                    values.append(name + "=" + Path("/sys/fs/cgroup", name).read_text().strip().replace("\n", ";"))
                except OSError:
                    pass
            print(f"HEARTBEAT elapsed={time.monotonic()-started:.1f}s last_reported_step={summary['completed_steps']} peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} cpu_s={time.process_time():.1f} " + " ".join(values), flush=True)

    def observe_step(loader):
        metrics = train_step(loader)
        step = manager.trainer.global_step + 1
        for name in ("total_loss", "grad_norm", "posterior_spans", "avg_log_probs", "bij_reg"):
            observed = float(getattr(metrics, name).mean)
            if not math.isfinite(observed):
                raise RuntimeError(f"Nonfinite {name} at step {step}: {observed}")
        if step == 1 or step % 10 == 0:
            summary["completed_steps"] = step
            summary["training"] = {name: float(getattr(metrics, name).mean) for name in
                                   ("total_loss", "grad_norm", "posterior_spans", "avg_log_probs", "bij_reg")}
            atomic_json(status_path, summary)
            print(f"PROGRESS step={step}/{g.num_steps} elapsed={time.monotonic()-started:.1f}s peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} metrics={summary['training']}", flush=True)
        return metrics

    def observe_annotations(model_ret, batch):
        records = annotate(model_ret, batch)
        count_prefix_hits(records, model_ret.extracted.matches.raw_ll,
                          manager.evaluator.vocab, g.min_word_length, top_k, counts)
        return records

    def observe_evaluation(stage):
        counts.clear()
        counts.update({key: 0 for key in ("gold", *top_k)})
        metrics = evaluate(stage)
        assert counts["gold"] > 0
        assert counts["gold"] == int(metrics.prf_exact_content_total_correct.total)
        assert 0 <= counts[1] <= counts[5] <= counts[10] <= counts["gold"]
        summary["evaluations"][stage] = {
            "original_evaluator": {name: float(getattr(metrics, f"prf_exact_content_{name}").total)
                                   for name in ("precision", "recall", "f1", "matches", "total_correct", "total_pred")},
            "prefix_top_k_diagnostic": {f"A@{k}": {"matches": counts[k], "eligible_gold": counts["gold"],
                                                    "accuracy": counts[k] / counts["gold"]} for k in top_k},
        }
        atomic_json(status_path, summary)
        return metrics

    with patch.object(manager.trainer, "train_one_step", observe_step), \
         patch.object(manager.evaluator, "evaluate", observe_evaluation), \
         patch.object(manager.evaluator, "_get_annotations_for_batch", observe_annotations):
        threading.Thread(target=memory_heartbeat, daemon=True).start()
        try:
            manager.run()
        finally:
            stop_heartbeat.set()
    assert summary["completed_steps"] == 3000
    assert "0_3000" in summary["evaluations"]
    manager.trainer.metric_writer.close()
    summary["status"] = "completed"
    atomic_json(status_path, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "vocab", "out"):
        cli.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    main(cli.parse_args())
