"""Fresh Gothic regularizer replication, same transductive sample, independent initialization."""
import argparse
import collections
from gothic_original_boundaries import install_training_mask, smoke, observe_fixed, fixed_summary
import hashlib
import json
import math
import os
import sys
import time
import threading
import resource
import random
import subprocess
import numpy as np
from pathlib import Path
from unittest.mock import patch

import torch

from dev_misc.arglib import g, parse_args, show_args
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds, Metric, Metrics
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager


def atomic_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def load_pilot_inputs(args):
    manifest = json.loads((args.sample / "manifest.json").read_text(encoding="utf-8"))
    corpus = args.sample / "train_100pct.tsv"
    from rebuild_gothic_independent import sha256
    if (sha256(corpus) != manifest["train_sha256"]
            or sha256(args.vocab) != manifest["vocabulary_sha256"]
            or manifest["provenance"] != "independent_replication"
            or manifest["seed"] != 20261130
            or manifest["train_fraction"] != 1.0
            or manifest["train_sentences"] != 3879
            or manifest["train_rows"] != 47729
            or manifest["train_sha256"] != manifest["corpus_sha256"]):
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


class ResumableSampler:
    """Same weighted with-replacement draws and character packing as native BatchSampler.
    Keep the boundary lookahead explicitly rather than hiding it in a generator frame.
    """
    def __init__(self, loader):
        self.loader = loader
        sampler = loader.batch_sampler
        assert sampler.training and g.downsample and not g.sort_by_length
        self.lengths = sampler.lengths
        self.weights = sampler.sample_weights
        self.indices = list(range(len(self.lengths)))
        self.pending = None
        self.batch_digest = bytes(32)

    def next_indices(self):
        batch = [] if self.pending is None else [self.pending]
        max_len = 0 if not batch else self.lengths[batch[0]]
        self.pending = None
        while True:
            index = int(np.random.choice(self.indices, 1, p=self.weights)[0])
            new_max = max(max_len, self.lengths[index])
            if new_max * (1 + len(batch)) > g.char_per_batch:
                assert batch
                self.pending = index
                return batch
            batch.append(index)
            max_len = new_max

    def next_batch(self):
        indices = self.next_indices()
        self.batch_digest = hashlib.sha256(self.batch_digest + json.dumps(indices).encode()).digest()
        return self.loader.collate_fn([self.loader.dataset[i] for i in indices]).cuda()

    def validate(self):
        rng = np.random.get_state()
        original = iter(self.loader.batch_sampler)
        expected = [list(next(original)) for _ in range(12)]
        np.random.set_state(rng)
        observed = [self.next_indices() for _ in range(12)]
        assert expected == observed, "Resumable sampler differs from native sampler"
        np.random.set_state(rng)
        self.pending = None
        print("SAMPLER_GATE_PASS 12 identical batches", flush=True)


def detached(metrics):
    def scalar(x):
        return x.detach() if isinstance(x, torch.Tensor) else x
    return Metrics(*(Metric(m.name, scalar(m.value),
                            scalar(m.weight) if m.report_mean else None,
                            report_mean=m.report_mean) for m in metrics))


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def main(args):
    corpus, manifest = load_pilot_inputs(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg", "FinalPgm", "--data_path", str(corpus), "--vocab_path", str(args.vocab),
                    "--log_dir", str(args.out)]
    sys.argv.extend(["--char_per_batch", "400", "--accum_gradients", "1", "--eval_interval", "100", "--check_interval", "100", "--no_save_alignment"])
    sys.argv.extend(["--bij_reg_hyper", str(args.bij_weight), "--random_seed", str(args.seed)])
    extending = args.target_step in (3200, 3400, 3600, 3800, 4000)
    if extending:
        assert args.paired_fresh and args.resume and os.environ.get("GOTHIC_SPAN_PILOT_ALPHA") == "0"
        sys.argv.extend(["--num_steps", "4000"])
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(f"CPU_CONFIG affinity={len(os.sched_getaffinity(0))} torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
    set_random_seeds(g.random_seed)
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert not args.require_checkpoint and not args.continuation and args.threads == 4
    assert args.lr_scale == 1.0
    if args.paired_fresh:
        assert args.seed == 83017 and args.local_only and args.chunk_steps == 200
        assert args.resume == (args.target_step > 200)
        if args.resume:
            assert not (args.init_only or args.expected_initial)
        else:
            assert args.init_only != bool(args.expected_initial)
    else:
        assert args.seed == 74823 and not args.init_only and not args.expected_initial
    assert args.target_step in (200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800,4000)
    assert args.bij_weight == (100 if args.target_step <= 2000 else 10)
    assert g.random_seed == args.seed
    assert not args.resume or (args.evidence_run_id and args.evidence_run_id.isdigit())
    assert args.resume or args.evidence_run_id is None
    if not args.local_only:
        assert os.environ.get('GITHUB_RUN_ID','').isdigit()
    assert g.bij_reg_hyper == args.bij_weight
    assert g.num_steps == (4000 if extending else 3000) and g.num_rounds == 1 and g.inference_mode == "old"
    assert not g.save_model_ret and g.span_candidates == "all"
    assert g.char_per_batch == 400 and g.accum_gradients == 1, "Native batch override did not take effect"
    print("NATIVE BATCH FULL CORPUS: char_per_batch=400, accum_gradients=1", flush=True)
    manager = ExtractManager()
    groups = len(manager.evaluator.dl.dataset)
    assert groups == manifest["train_sentences"]
    reconstruction = json.loads(args.vocab.with_name("provenance.json").read_text(encoding="utf-8"))
    actual_vocab_size = len(manager.model.vocab)
    assert reconstruction["kind"] == manifest["provenance"]
    assert actual_vocab_size == reconstruction["counts"]["vocabulary_unique_ipa_entries"]
    summary = dict(data=manifest, reference_vocab_size=actual_vocab_size,
                   evaluation_scope="full_corpus_transductive", configuration=g.as_dict(),
                   completed_steps=0, evaluations={})
    summary["configuration"] = json.loads(json.dumps(summary["configuration"], default=str))
    summary["variant"] = "fresh_full_scheduled_100_10_native_400x1_v1"
    summary["fresh_replication"] = dict(seed=args.seed, source_step=0, bij_schedule=[[1,2000,100],[2001,3000,10]], lr_scale=1.0, scope="full_corpus_transductive")
    summary["note"] = "Original word-boundary training; unmasked Audit C is diagnostic only. Original score, inventory, batch and fixed span prior preserved. Observed span lengths 1..max word in batch; original diagonal alignment band retained."
    summary["variant"] = "original_boundaries_native_400x1_v1"
    if not args.frozen_checkpoint:
        install_training_mask(manager.model)
    reference = json.loads(args.reference_status.read_text())
    status_path = g.log_dir / "pilot-status.json"
    atomic_json(status_path, summary)

    trainer = manager.trainer
    loader = manager.dl_reg[trainer.tracker.tasks[0]]
    sampler = ResumableSampler(loader)
    sampler.validate()
    def verify_initial():
        assert not (args.store / "checkpoint.pt").exists()
        assert trainer.global_step == 0
        before = rng_state()
        model_hash = hashlib.sha256()
        for name, tensor in sorted(trainer.model.state_dict().items()):
            plain = tensor.detach().rename(None).cpu().contiguous()
            model_hash.update(json.dumps([name, str(plain.dtype), list(plain.shape)]).encode())
            model_hash.update(plain.numpy().tobytes())
        planned = [sampler.next_indices() for _ in range(g.num_steps)]
        restore_rng(before)
        sampler.pending = None
        optimizer = trainer.optimizer.state_dict()
        assert not optimizer["state"], "The fresh optimizer already has state"
        numpy_state = before["numpy"]
        fingerprint = dict(
            step=0, seed=args.seed, model_sha256=model_hash.hexdigest(),
            initial_optimizer=optimizer,
            corpus_sha256=manifest["train_sha256"], vocab_sha256=manifest["vocabulary_sha256"],
            planned_batches_sha256=hashlib.sha256(json.dumps(planned).encode()).hexdigest(),
            python_rng_sha256=hashlib.sha256(repr(before["python"]).encode()).hexdigest(),
            numpy_rng_sha256=hashlib.sha256(json.dumps([numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]).encode()).hexdigest(),
            torch_rng_sha256=hashlib.sha256(before["torch"].numpy().tobytes()).hexdigest(),
        )
        atomic_json(args.out / "initial.json", fingerprint)
        if args.expected_initial:
            assert (args.out / "initial.json").read_bytes() == args.expected_initial.read_bytes(), "Initial weights, optimizer, RNG or batch order differ"
        print("FRESH_INITIAL", json.dumps(fingerprint, sort_keys=True), flush=True)
    assert g.eval_interval == 100 and g.check_interval == 100 and not g.save_alignment
    train_step = trainer.train_one_step
    evaluate = manager.evaluator.evaluate
    annotate = manager.evaluator._get_annotations_for_batch
    top_k = (1, 5, 10)
    counts = dict()
    blind = dict()
    fixed_counts = collections.Counter()
    fixed_rows = []
    if os.environ.get("GOTHIC_SPAN_PILOT") == "1":
        from gothic_span_pilot_eval import observe_blind_c
    else:
        observe_blind_c = None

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
        return detached(metrics)

    def observe_annotations(model_ret, batch):
        records = annotate(model_ret, batch)
        count_prefix_hits(records, model_ret.extracted.matches.raw_ll,
                          manager.evaluator.vocab, g.min_word_length, top_k, counts)
        if observe_blind_c is not None:
            observe_blind_c(records, model_ret, batch, manager.evaluator.vocab, g.min_word_length, blind)
        observe_fixed(manager.model, records, model_ret, batch, manager.evaluator.vocab, g.min_word_length, fixed_counts, fixed_rows)
        return records

    def observe_evaluation(stage):
        fixed_counts.clear()
        fixed_rows.clear()
        counts.clear()
        counts.update({key: 0 for key in ("gold", *top_k)})
        blind.update({key: 0 for key in ("gold", *top_k)})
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
        if observe_blind_c is not None:
            assert counts["gold"] == blind["gold"] == 7066
            if not args.paired_fresh and stage == "0_2600":
                assert tuple(counts[k] for k in top_k) == (2317, 2863, 2896)
                assert blind[10] == 3978
            if not args.paired_fresh and stage == "0_2800" and os.environ.get("GOTHIC_SPAN_PILOT_ALPHA") == "0":
                assert tuple(counts[k] for k in top_k) == (2068, 2578, 2770)
            summary["evaluations"][stage]["blind_span_top_k"] = {
                f"A@{k}": {"matches": blind[k], "eligible_gold": blind["gold"],
                            "accuracy": blind[k] / blind["gold"]} for k in top_k}
        if args.paired_fresh:
            summary["evaluations"][stage]["training_batches_sha256"] = sampler.batch_digest.hex()
        summary["evaluations"][stage]["original_word_boundaries"] = fixed_summary(fixed_counts)
        if stage != "0_0" and not args.frozen_checkpoint:
            assert summary["evaluations"][stage]["training_batches_sha256"] == reference["evaluations"][stage]["training_batches_sha256"], "Historical batch digest mismatch"
        if args.frozen_checkpoint:
            for field in ("blind_span_top_k","prefix_top_k_diagnostic"):
                assert summary["evaluations"][stage][field] == reference["evaluations"][stage][field], ("Frozen baseline replay mismatch",field)
            print("FROZEN_BASELINE_EXACT_REPLAY_PASS",stage,flush=True)
        (args.out / (stage+"-fixed-occurrences.jsonl")).write_text("".join(json.dumps(x)+"\n" for x in fixed_rows))
        print("ORIGINAL_WORD_BOUNDARY_GATE_PASS",stage,flush=True)
        atomic_json(status_path, summary)
        print(f"EVALUATION stage={stage} results={summary['evaluations'][stage]}", flush=True)
        return metrics

    checkpoint = args.store / "checkpoint.pt"
    schedule_names = ("bij_reg", "ent_reg", "global_baseline", "temperature", "pr_hyper",
                      "context_weight", "er", "ins_del_cost")
    tracker_names = ("round", "total_step", "check", "eval", "save")
    arm = os.environ.get("GOTHIC_SPAN_PILOT_ALPHA", "0")

    def next_batch_fingerprint():
        before = rng_state()
        pending = sampler.pending
        try:
            upcoming = [sampler.next_indices() for _ in range(12)]
        finally:
            restore_rng(before)
            sampler.pending = pending
        return hashlib.sha256(json.dumps(upcoming).encode()).hexdigest()

    def persist(accum, phase):
        step = trainer.global_step
        payload = dict(version=1, variant=summary["variant"], manifest=manifest,
                       step=step, phase=phase, model=trainer.model.state_dict(),
                       optimizer=trainer.optimizer.state_dict(),
                       schedule={n: getattr(trainer, n) for n in schedule_names},
                       counters={n: trainer.tracker[n].value for n in tracker_names},
                       rng=rng_state(), pending=sampler.pending,
                       eval_batches=manager.evaluator.dl.batch_sampler.idx_batches,
                       accum=[(m.name, m.value, m.weight if m.report_mean else None, m.report_mean)
                              for m in accum], summary=summary, threads=args.threads)
        if args.paired_fresh:
            payload["paired_arm"] = arm
            payload["batch_digest"] = sampler.batch_digest.hex()
            payload["next_batch_sha256"] = next_batch_fingerprint()
        temp = checkpoint.with_suffix(".tmp")
        torch.save(payload, temp)
        temp.replace(checkpoint)
        atomic_json(args.store / "pilot-status.json", summary)
        if not args.local_only:
            subprocess.run(["git", "-C", str(args.store), "add", "checkpoint.pt", "pilot-status.json"], check=True)
            subprocess.run(["git", "-C", str(args.store), "commit", "-m", f"Gothic checkpoint {step} {phase}"], check=True)
            subprocess.run(["git", "-C", str(args.store), "push", "origin", "HEAD:refs/heads/reproduction/gothic-fresh-evidence-"+(args.evidence_run_id or os.environ["GITHUB_RUN_ID"])+"-"+str(args.seed)], check=True)
        print(f"PERSISTED step={step} phase={phase}", flush=True)

    def resumable_train(dl_reg):
        accum = Metrics()
        if args.paired_fresh and not args.resume:
            verify_initial()
            if args.init_only:
                before=rng_state()
                pending=sampler.pending
                digest=sampler.batch_digest
                try:
                    smoke(trainer.model,sampler.next_batch())
                finally:
                    restore_rng(before)
                    sampler.pending=pending
                    sampler.batch_digest=digest
                trainer.model.eval()
                with torch.no_grad():
                    observe_evaluation("0_0")
                return
        if args.resume:
            if not checkpoint.is_file():
                raise RuntimeError("Required checkpoint missing; refusing fresh start")
            state = torch.load(checkpoint, map_location="cpu")
            assert state["version"] == 1 and state["variant"] == summary["variant"]
            assert state["manifest"] == manifest and state["threads"] == args.threads == 4
            assert state["phase"] in ("post_step", "pre_eval")
            assert 0 < state["step"] <= g.num_steps
            saved = state["summary"]
            assert saved["fresh_replication"] == summary["fresh_replication"]
            assert saved["completed_steps"] == state["step"]
            assert saved["configuration"]["random_seed"] == args.seed
            # Paths and logging destinations change between runners; scientific settings must not.
            ignore = {"data_path", "vocab_path", "log_dir", "bij_reg_hyper"}
            old_weight = saved["configuration"]["bij_reg_hyper"]
            expected_old = 100 if state["step"] <= 2000 else 10
            assert old_weight == expected_old
            if old_weight != args.bij_weight:
                assert state["phase"] == "post_step" and (state["step"] == 2000 and old_weight == 100 and args.bij_weight == 10), "Unplanned schedule transition"
                print(f"BIJ_TRANSITION step={state['step']} {old_weight}->{args.bij_weight}", flush=True)
            current_configuration = summary["configuration"]
            extension = {"recipe_reference_run": 47305978841, "source_step": 3000, "target_step": 4000, "bij_weight": 10}
            if extending:
                assert state["counters"]["round"] == 0
                if state["step"] == 3000:
                    assert saved["configuration"]["num_steps"] == 3000 and current_configuration["num_steps"] == 4000
                    assert "extension" not in saved
                    ignore.add("num_steps")
                else:
                    assert saved["configuration"]["num_steps"] == 4000 and saved["extension"] == extension
            assert {k:v for k,v in saved["configuration"].items() if k not in ignore} == {k:v for k,v in summary["configuration"].items() if k not in ignore}, "Configuration changed"
            assert json.loads((args.store / "pilot-status.json").read_text()) == saved, "Checkpoint/status mismatch"
            assert set(state["schedule"]) == set(schedule_names)
            assert set(state["counters"]) == set(tracker_names)
            trainer.model.load_state_dict(state["model"], strict=True)
            trainer.optimizer.load_state_dict(state["optimizer"])
            for n, v in state["schedule"].items():
                setattr(trainer, n, v)
            for n, v in state["counters"].items():
                trainer.tracker[n]._pbar.count = v
            sampler.pending = state["pending"]
            manager.evaluator.dl.batch_sampler.idx_batches = state["eval_batches"]
            accum = Metrics(*(Metric(n, v, w, report_mean=r) for n,v,w,r in state["accum"]))
            summary.update(saved)
            summary["configuration"] = current_configuration
            if extending:
                summary["extension"] = extension
            restore_rng(state["rng"])
            assert trainer.global_step == state["step"]
            if args.paired_fresh:
                assert state["phase"] == "post_step" and state["step"] == args.target_step - 200
                assert state["paired_arm"] == arm
                sampler.batch_digest = bytes.fromhex(state["batch_digest"])
                assert len(sampler.batch_digest) == 32
                assert sampler.batch_digest.hex() == saved["evaluations"][f"0_{state['step']}"]["training_batches_sha256"]
                assert next_batch_fingerprint() == state["next_batch_sha256"], "Resumed sampler/RNG mismatch"
                print("PAIRED_RESUME_GATE_PASS", state["step"], state["next_batch_sha256"], flush=True)
                if args.verify_resume_only:
                    return
            print(f"RESUME_GATE_PASS seed={args.seed} step={trainer.global_step} phase={state['phase']}", flush=True)
            if state["phase"] == "pre_eval":
                trainer.try_check(accum)
                ev = trainer.try_evaluate()
                trainer.try_save(ev)
                persist(accum, "post_step")
        elif checkpoint.exists():
            raise RuntimeError("Fresh replication refuses an existing checkpoint")
        start = trainer.global_step
        assert args.resume or start == 0, "Fresh replication must start at zero"
        target = min(g.num_steps, start + args.chunk_steps) if args.target_step is None else args.target_step
        assert 0 < target <= g.num_steps
        assert start >= (0 if args.bij_weight == 100 else 2000)
        assert target <= (2000 if args.bij_weight == 100 else g.num_steps)
        assert g.bij_reg_hyper == args.bij_weight
        if start >= target:
            print(f"TARGET_ALREADY_REACHED start={start} target={target}", flush=True)
            return
        if args.target_step is not None and target - start > args.chunk_steps:
            raise RuntimeError(f"Checkpoint {start} too far behind target {target}")
        # The native first DataLoader iterator consumes a torch RNG seed.
        if start == 0:
            torch.empty((), dtype=torch.int64).random_()
        # Reporting only: local wall clock; never included in checkpoint state.
        progress_started = time.monotonic()
        print(f"RUN_START phase={args.out.name} threads={args.threads} from={start} to={target} model_goal={g.num_steps}", flush=True)
        while trainer.global_step < target:
            task = trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            metrics = trainer.train_one_step(loader)
            accum += metrics
            trainer.update(trainer.main_tname)
            step = trainer.global_step
            summary["completed_steps"] = step
            if step % g.eval_interval == 0:
                persist(accum, "pre_eval")
            trainer.try_check(accum)
            ev = trainer.try_evaluate()
            trainer.try_save(ev)
            if step % 25 == 0 or step == target:
                persist(accum, "post_step")
            elapsed_progress = time.monotonic() - progress_started
            finished_progress = step - start
            seconds_per_step = elapsed_progress / finished_progress
            eta_seconds = max(0, target - step) * seconds_per_step
            percent = 100.0 * finished_progress / (target - start)
            model_percent = 100.0 * step / g.num_steps
            print(f"RUN_PROGRESS phase={args.out.name} threads={args.threads} step={step}/{target} "
                  f"phase_progress={percent:.1f}% model_step={step}/{g.num_steps} model_progress={model_percent:.1f}% "
                  f"elapsed={elapsed_progress:.1f}s avg={seconds_per_step:.2f}s/step eta_phase={eta_seconds:.0f}s "
                  f"peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}", flush=True)
        print(f"RUN_COMPLETE phase={args.out.name} threads={args.threads} step={target}/{target} phase_progress=100%", flush=True)

    if args.frozen_checkpoint:
        state=torch.load(args.frozen_checkpoint,map_location="cpu")
        assert state["step"]==4000 and state["phase"]=="post_step" and state["paired_arm"]=="0"
        assert state["manifest"]==manifest and state["summary"]==reference
        assert reference["configuration"]["random_seed"]==83017
        ignore={"data_path","vocab_path","log_dir"}
        assert {k:v for k,v in summary["configuration"].items() if k not in ignore}=={k:v for k,v in reference["configuration"].items() if k not in ignore}
        trainer.model.load_state_dict(state["model"],strict=True)
        for n,v in state["schedule"].items(): setattr(trainer,n,v)
        for n,v in state["counters"].items(): trainer.tracker[n]._pbar.count=v
        manager.evaluator.dl.batch_sampler.idx_batches=state["eval_batches"]
        restore_rng(state["rng"])
        trainer.model.requires_grad_(False)
        trainer.model.eval()
        with torch.no_grad(), patch.object(manager.evaluator,"_get_annotations_for_batch",observe_annotations):
            observe_evaluation("0_4000")
        assert all(torch.equal(v.rename(None),state["model"][k].rename(None)) for k,v in trainer.model.state_dict().items())
        trainer.metric_writer.close()
        print("FROZEN_WEIGHTS_UNCHANGED_PASS",flush=True)
        return
    with patch.object(trainer, "train", resumable_train), \
         patch.object(loader, "get_next_batch", sampler.next_batch), \
         patch.object(manager.trainer, "train_one_step", observe_step), \
         patch.object(manager.evaluator, "evaluate", observe_evaluation), \
         patch.object(manager.evaluator, "_get_annotations_for_batch", observe_annotations):
        threading.Thread(target=memory_heartbeat, daemon=True).start()
        try:
            manager.run()
        finally:
            stop_heartbeat.set()
    manager.trainer.metric_writer.close()
    if args.init_only or args.verify_resume_only:
        return
    assert summary["completed_steps"] > 0
    summary["status"] = "completed" if summary["completed_steps"] == g.num_steps else "chunk_completed"
    atomic_json(status_path, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "vocab", "out"):
        cli.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    cli.add_argument("--reference-status",required=True,type=lambda v:Path(v).resolve())
    cli.add_argument("--frozen-checkpoint",type=lambda v:Path(v).resolve())
    cli.add_argument("--store", required=True, type=lambda v: Path(v).resolve())
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--chunk-steps", type=int, default=100)
    cli.add_argument("--target-step", type=int)
    cli.add_argument("--allow-validated-thread-transition", action="store_true")
    cli.add_argument("--local-only", action="store_true")
    cli.add_argument("--require-checkpoint", action="store_true")
    cli.add_argument("--lr-scale", type=float, choices=(1.0,0.5), default=1.0)
    cli.add_argument("--bij-weight", type=float, choices=(100.0,10.0), default=100.0)
    cli.add_argument("--continuation", action="store_true")
    cli.add_argument("--seed", type=int, required=True, choices=(74823, 83017))
    cli.add_argument("--paired-fresh", action="store_true")
    cli.add_argument("--init-only", action="store_true")
    cli.add_argument("--verify-resume-only", action="store_true")
    cli.add_argument("--expected-initial", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--evidence-run-id")
    args = cli.parse_args()
    if args.verify_resume_only and not (args.paired_fresh and args.resume):
        cli.error("--verify-resume-only requires a paired resume")
    main(args)
