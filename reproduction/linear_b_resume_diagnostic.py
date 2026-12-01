"""Twenty-step Linear B numerical diagnostic; isolated checkpoints, no gold."""
import argparse
import math
import shutil
import time
from pathlib import Path
from unittest.mock import patch
import torch
from linear_b_adapter import initialize, SCHEDULE
from run_gothic_resumable import ResumableSampler, rng_state, restore_rng, detached
from dev_misc.trainlib import Metrics, Metric
from dev_misc import g

COUNTERS = ("round", "total_step", "check", "eval", "save")

def run(args):
    manager, identity = initialize(args)
    trainer = manager.trainer
    loader = manager.dl_reg[trainer.tracker.tasks[0]]
    sampler = ResumableSampler(loader)
    sampler.validate()
    path = args.out / "checkpoint.pt"
    assert not path.exists()
    def save(accum):
        state = dict(version=1, variant="linear_b_tacl_v1", identity=identity,
                     step=trainer.global_step, phase="post_step", threads=args.threads,
                     model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                     schedule={n:getattr(trainer,n) for n in SCHEDULE},
                     counters={n:trainer.tracker[n].value for n in COUNTERS},
                     rng=rng_state(), pending=sampler.pending,
                     eval_batches=manager.evaluator.dl.batch_sampler.idx_batches,
                     accum=[(m.name,m.value,m.weight if m.report_mean else None,m.report_mean) for m in accum])
        temp = path.with_suffix(".tmp")
        torch.save(state,temp)
        temp.replace(path)
        shutil.copyfile(path, args.out / f"checkpoint-{state['step']}.pt")
        print(f"PERSISTED step={state['step']}",flush=True)
    def train(dl_reg):
        accum = Metrics()
        if args.resume:
            state = torch.load(args.resume,map_location="cpu")
            assert state["version"] == 1 and state["variant"] == "linear_b_tacl_v1"
            assert state["phase"] == "post_step" and state["identity"] == identity
            assert state["threads"] == args.threads
            trainer.model.load_state_dict(state["model"],strict=True)
            trainer.optimizer.load_state_dict(state["optimizer"])
            for n,v in state["schedule"].items():
                setattr(trainer,n,v)
            for n,v in state["counters"].items():
                trainer.tracker[n]._pbar.count = v
            sampler.pending = state["pending"]
            manager.evaluator.dl.batch_sampler.idx_batches = state["eval_batches"]
            accum = Metrics(*(Metric(n,v,w,report_mean=r) for n,v,w,r in state["accum"]))
            restore_rng(state["rng"])
            assert trainer.global_step == state["step"]
        start = trainer.global_step
        assert 0 <= start < args.target < g.eval_interval
        if start == 0:
            torch.empty((),dtype=torch.int64).random_()
        t = time.monotonic()
        print(f"RUN_START from={start} to={args.target} threads={args.threads}",flush=True)
        while trainer.global_step < args.target:
            task = trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            metrics = trainer.train_one_step(loader)
            for n in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg"):
                assert math.isfinite(float(getattr(metrics,n).mean)), n
            accum += detached(metrics)
            trainer.update(trainer.main_tname)
            # No evaluation at these steps, as in the regular 100-step cadence.
            trainer.try_check(accum)
            step = trainer.global_step
            print(f"RUN_PROGRESS step={step}/{args.target} elapsed={time.monotonic()-t:.1f}s loss={float(metrics.total_loss.mean):.9g}",flush=True)
            if step in (5, 10, 20) or step == args.target:
                save(accum)
    with patch.object(trainer,"train",train), patch.object(loader,"get_next_batch",sampler.next_batch):
        manager.run()
    trainer.metric_writer.close()
    print("RUN_COMPLETE",args.target,flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("blind","out"):
        p.add_argument("--"+n,required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--threads",type=int,choices=(4,),default=4)
    p.add_argument("--target",required=True,type=int,choices=(5,10,20))
    p.add_argument("--resume",type=lambda x:Path(x).resolve())
    run(p.parse_args())
