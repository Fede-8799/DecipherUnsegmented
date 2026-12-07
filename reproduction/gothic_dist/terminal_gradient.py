"""Measure the first gradient from two frozen step-4200 endpoints, without an update."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from compare import summary
from rank import CORPUS, VOCAB, digest


def take(args):
    from dev_misc.arglib import g, parse_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from dev_misc.trainlib import set_random_seeds
    from run_gothic_full_native import ResumableSampler, restore_rng
    from xib.cfg import reg
    from xib.model.log_tensor import LogTensor
    import xib.training.trainer as training
    from xib.training.manager import ExtractManager

    assert digest(args.corpus)==CORPUS and digest(args.vocab)==VOCAB
    state=torch.load(args.checkpoint,map_location="cpu")
    assert state["step"]==4200 and state["phase"]=="post_step"
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(args.corpus),"--vocab_path",str(args.vocab),
        "--log_dir",str(args.output.with_suffix(".logdir")),"--char_per_batch","400",
        "--accum_gradients","1","--eval_interval","100","--check_interval","100",
        "--no_save_alignment","--bij_reg_hyper","10","--random_seed","83017","--num_steps","10000"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    manager=ExtractManager()
    trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader)
    sampler.validate()
    metrics={}
    clip=training.clip_grad_norm_

    def capture(prefix):
        for name,p in trainer.model.named_parameters():
            if p.grad is not None:
                raw=p.grad.detach().rename(None).cpu()
                assert bool(torch.isfinite(raw).all()),name
                metrics[prefix+"."+name]=raw.numpy().copy()

    def clipped(params,limit):
        capture("raw")
        norm=clip(params,limit)
        capture("clipped")
        return norm

    def read_only_update(dl_reg):
        trainer.model.load_state_dict(state["model"],strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        for key,value in state["schedule"].items():
            setattr(trainer,key,value)
        for key,value in state["counters"].items():
            trainer.tracker[key]._pbar.count=value
        assert trainer.global_step==4200 and g.optim_cls=="sgd"
        restore_rng(state["rng"])
        sampler.pending=state["pending"]
        planned=[sampler.next_indices() for _ in range(12)]
        assert hashlib.sha256(json.dumps(planned).encode()).hexdigest()==state["next_batch_sha256"]
        restore_rng(state["rng"])
        sampler.pending=state["pending"]
        assert dl_reg[trainer.tracker.draw_task()] is loader
        with patch.object(trainer.optimizer,"step",lambda:None), patch.object(loader,"get_next_batch",sampler.next_batch), patch.object(training,"clip_grad_norm_",clipped):
            trainer.train_one_step(loader)
        assert trainer.global_step==4200
        consumed=hashlib.sha256(bytes.fromhex(state["batch_digest"])+json.dumps(planned[0]).encode()).digest()
        root_digest=hashlib.sha256(bytes(32)+json.dumps(planned[0]).encode()).digest()
        assert sampler.batch_digest==root_digest
        args.output.with_suffix(".json").write_text(json.dumps({"step":4200,"batch":planned[0],
                                                                 "training_digest_if_appended":consumed.hex()})+"\n")

    with patch.object(trainer,"train",read_only_update):
        manager.run()
    np.savez(args.output,**metrics)
    trainer.metric_writer.close()


def compare(root):
    ref,a=[json.loads((root/f"{k}-next-gradient.json").read_text()) for k in ("serial","replica")]
    assert ref==a and ref["step"]==4200
    with np.load(root/"serial-next-gradient.npz",allow_pickle=False) as left, np.load(root/"replica-next-gradient.npz",allow_pickle=False) as right:
        assert set(left)==set(right) and len(left)>0
        delta={key:summary(left[key],right[key]) for key in sorted(left)}
    (root/"terminal-gradient-diagnostic.json").write_text(json.dumps({
        "scope":"next native batch from frozen step 4200; no update",
        "batch":ref["batch"],"per_tensor":delta},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","corpus","vocab","output","compare"):
        p.add_argument("--"+key,type=lambda value:Path(value).resolve())
    a=p.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        take(a)
