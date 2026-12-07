"""Run a native Gothic block or one of its five external DP ranks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from exchange import ACK_KEYS, RANKS, RankZero, cohort, finite, worker
from mailbox import Mailbox


CORPUS = "8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
VOCAB = "cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"


def digest(file):
    with file.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            sha.update(block)
        return sha.hexdigest()


def stamp(root, start):
    record = json.loads((root/"distributed.json").read_text())
    expected = {"protocol": "gothic-vocab-83017-v1", "step": start, "seed": 83017,
                "corpus": CORPUS, "vocab": VOCAB, "ranks": RANKS, "origin": os.environ["GOTHIC_ORIGIN"]}
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"Checkpoint provenance mismatch: {key}")
    files = ("checkpoint.pt", "pilot-status.json")
    if record["files"] != {name: digest(root/name) for name in files}:
        raise ValueError("Checkpoint checksum mismatch")
    return record


def checkpoint(root, a, parent, timing, prior):
    record = dict(protocol="gothic-vocab-83017-v1", step=a.end, seed=83017,
                  corpus=CORPUS, vocab=VOCAB, ranks=RANKS,
                  origin=os.environ["GOTHIC_ORIGIN"], parent=parent,
                  run=os.environ.get("GITHUB_RUN_ID"), attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
                  files={n: digest(root/n) for n in ("checkpoint.pt", "pilot-status.json")},
                  blocks=prior + [{k: v for k, v in timing.items() if k != "updates"}])
    dest = root/"distributed.tmp"
    dest.write_text(json.dumps(record, indent=2)+"\n")
    dest.replace(root/"distributed.json")


def prepare_worker():
    from dev_misc.arglib import g, parse_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from xib.cfg import reg
    from xib.model.extract_model import ExtractModel
    from xib.model.log_tensor import LogTensor
    from xib.training.manager import ExtractManager  # Registers the historical FinalPgm arguments.

    worker_log = Path(tempfile.mkdtemp(prefix="gothic-worker-")) / "native"
    sys.argv[1:] = ["--cfg", "FinalPgm", "--log_dir", str(worker_log)]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if g.input_format != "text" or g.optim_cls != "sgd":
        raise ValueError("Wrong native worker configuration")

    class Kernel:
        _get_matches = ExtractModel._get_matches
        _update_fs = ExtractModel._update_fs

    return Kernel()


def coordinator(a, box):
    from xib.model.extract_model import ExtractModel
    import xib.training.trainer as trainer_module
    from xib.training.trainer import ExtractTrainer
    from core_adapter import native_core

    root = a.output / "state"
    root.mkdir(parents=True, exist_ok=True)
    if digest(a.sample/"train_100pct.tsv") != CORPUS or digest(a.vocab) != VOCAB:
        raise ValueError("Immutable corpus or vocabulary checksum failed")
    prior = []
    if a.start:
        record = stamp(root, a.start)
        prior = record.get("blocks", [])
        parent = record["files"]["checkpoint.pt"]
    else:
        if any(root.iterdir()):
            raise ValueError("A zero-start run requires an empty state directory")
        parent = None

    begin = time.monotonic()
    if box is not None:
        cohort(box, 0)
    broker = RankZero(box, a.start, a.end) if box is not None else None
    native = ExtractModel._get_matches
    native_step = ExtractTrainer.train_one_step
    active = False
    raw = {}
    phase = {"calls": 0}

    def matches(self, costs, spans, lengths):
        if not active:
            return native(self, costs, spans, lengths)
        phase["calls"] += 1
        if broker is None:
            result = native(self, costs, spans, lengths)
        else:
            result = broker.matches(self, lambda *xs: native(self, *xs), costs, spans, lengths)
        if a.smoke:
            raw["scores.matches"] = result.ll.detach().rename(None).cpu().numpy().copy()
        return result

    def capture(trainer, label):
        for name, parameter in trainer.model.named_parameters():
            if parameter.grad is not None:
                finite(parameter.grad, name)
                if a.smoke:
                    raw[label+"."+name] = parameter.grad.detach().rename(None).cpu().numpy().copy()

    limit = trainer_module.clip_grad_norm_
    def step(trainer, loader):
        nonlocal active
        current = trainer.global_step
        if broker is not None and current != broker.step:
            raise ValueError("Native counter diverged from exchange step")
        phase["calls"] = 0
        before = time.monotonic()
        if a.smoke:
            for name, parameter in trainer.model.state_dict().items():
                raw["initial."+name] = parameter.detach().rename(None).cpu().numpy().copy()

        def clip(parameters, max_norm):
            capture(trainer, "gradient_raw")
            result = limit(parameters, max_norm)
            finite(result, "gradient norm")
            capture(trainer, "gradient_clipped")
            return result

        active = True
        try:
            with patch.object(trainer_module, "clip_grad_norm_", clip):
                metrics = native_step(trainer, loader)
        finally:
            active = False
        if phase["calls"] != 1:
            raise ValueError("Native trainer did not call exactly one edit DP per update")
        if broker is not None:
            broker.complete(time.monotonic()-before)
        if a.smoke:
            for name, parameter in trainer.model.state_dict().items():
                finite(parameter, name)
                raw["updated."+name] = parameter.detach().rename(None).cpu().numpy().copy()
            (a.output/"smoke-value.json").write_text(json.dumps({
                "loss": float(metrics.total_loss.mean), "gradient_norm": float(metrics.grad_norm.mean),
                "optimizer": trainer.optimizer.state_dict(), "rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            })+"\n")
        return metrics

    arguments = argparse.Namespace(
        sample=a.sample, vocab=a.vocab, out=a.output/"training", store=root,
        threads=4, chunk_steps=200, target_step=a.end, start_step=a.start,
        local_only=True, allow_validated_thread_transition=False, require_checkpoint=False,
        lr_scale=1.0, bij_weight=100.0 if a.start < 2000 else 10.0, continuation=False,
        seed=83017, paired_fresh=True, extend_to_10000=a.start>=3000, init_only=False,
        verify_resume_only=False, expected_initial=a.initial if a.start==0 else None,
        resume=a.start>0, evidence_run_id=(os.environ.get("GITHUB_RUN_ID","1") if a.start else None),
        smoke=a.smoke,
    )
    with patch.object(ExtractModel, "_get_matches", matches), patch.object(ExtractTrainer, "train_one_step", step):
        native_core(a.core).main(arguments)
    if broker is not None:
        if broker.step != a.end or len(broker.latency) != a.end - a.start:
            raise ValueError("Coordinator did not finish the requested block")
        box.send("finished", ok=np.array([1], dtype=np.uint8))
    if a.smoke:
        np.savez(a.output/"smoke-tensors.npz", **raw)
    result = {"start": a.start, "end": a.end, "wall_seconds": time.monotonic()-begin,
              "transport": box.timing if box is not None else None,
              "updates": broker.latency if broker is not None else []}
    if not a.smoke:
        checkpoint(root, a, parent, result, prior)
    (a.output/"timing.json").write_text(json.dumps(result, indent=2)+"\n")
    print("GOTHIC_COORDINATOR_COMPLETE", a.start, a.end, result["wall_seconds"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank", type=int, required=True, choices=range(RANKS))
    p.add_argument("--scope", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--serial", action="store_true")
    for name in ("sample", "vocab", "output", "initial", "core"):
        p.add_argument(f"--{name}", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    local = "GOTHIC_LOCAL_RELAY" in os.environ and "GOTHIC_RELAY_URL" not in os.environ
    assert not a.serial or (a.smoke and a.rank == 0)
    assert 0 <= a.start < a.end <= 4200
    if a.smoke:
        assert (a.start, a.end) == (0, 1)
    elif not local:
        assert a.start % 200 == 0 and a.end-a.start == 200
    box = None if a.serial else Mailbox(a.scope)
    if a.rank:
        worker(box, a.rank, a.start, a.end, prepare_worker())
    else:
        coordinator(a, box)


if __name__ == "__main__":
    main()
