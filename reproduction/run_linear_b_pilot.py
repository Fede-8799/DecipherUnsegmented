"""Resumable blind Linear B pilot; native objective, no gold in training."""
import argparse
import math
import json
import os
import subprocess
import resource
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
    args.store.mkdir(parents=True, exist_ok=True)
    path = args.store / "checkpoint.pt"
    assert (not path.exists()) or (args.resume == path)
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    namespace = "linear-b-v2-checkpoints-" if "v2" in identity else "linear-b-checkpoints-"
    latest = {}
    def save(accum):
        state = dict(version=1, variant="linear_b_tacl_v1", identity=identity,
                     step=trainer.global_step, phase="post_step", threads=args.threads, run_id=run_id,
                     model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                     schedule={n:getattr(trainer,n) for n in SCHEDULE},
                     counters={n:trainer.tracker[n].value for n in COUNTERS},
                     rng=rng_state(), pending=sampler.pending,
                     eval_batches=manager.evaluator.dl.batch_sampler.idx_batches,
                     accum=[(m.name,m.value,m.weight if m.report_mean else None,m.report_mean) for m in accum])
        temp = path.with_suffix(".tmp")
        torch.save(state,temp)
        temp.replace(path)
        status = dict(run_id=run_id, completed_steps=state["step"], training=latest, goal=3000)
        status_file = args.store / "linear-b-status.json"
        pending = status_file.with_suffix(".tmp")
        pending.write_text(json.dumps(status, indent=2)+"\n",encoding="utf-8")
        pending.replace(status_file)
        if args.publish:
            assert run_id.isdigit()
            subprocess.run(["git","-C",str(args.store),"add","checkpoint.pt","linear-b-status.json"],check=True)
            subprocess.run(["git","-C",str(args.store),"commit","-m",f"Linear B checkpoint {state['step']}"],check=True)
            subprocess.run(["git","-C",str(args.store),"push","origin","HEAD:refs/heads/reproduction/"+namespace+run_id],check=True)
        print(f"PERSISTED step={state['step']}",flush=True)
    def train(dl_reg):
        accum = Metrics()
        if args.resume:
            state = torch.load(args.resume,map_location="cpu")
            assert state["version"] == 1 and state["variant"] == "linear_b_tacl_v1"
            assert state["phase"] == "post_step" and state["identity"] == identity
            assert state["threads"] == args.threads and state["run_id"] == run_id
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
        assert 0 <= start <= args.target <= g.num_steps
        if start == args.target:
            print("TARGET_ALREADY_REACHED",start,flush=True)
            return
        if args.publish:
            assert args.target-start <= 100
            assert args.resume or args.target == 100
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
            trainer.try_check(accum)
            # No native gold evaluator: the unpaired lexical corpus has no labels.
            # Advance the normal counters and preserve native save cadence.
            # Independent blind dev inference is run in a fresh process.
            trainer.update(trainer.eval_tname)
            trainer.try_save(None)
            step = trainer.global_step
            latest.update({n:float(getattr(metrics,n).mean) for n in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg")})
            elapsed=time.monotonic()-t
            rate=elapsed/(step-start)
            print(f"RUN_PROGRESS step={step}/{args.target} model={100*step/3000:.2f}% elapsed={elapsed:.1f}s avg={rate:.2f}s/step eta_chunk={(args.target-step)*rate:.0f}s peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} loss={latest['total_loss']:.9g}",flush=True)
            if step % 25 == 0 or step == args.target:
                save(accum)
    with patch.object(trainer,"train",train), patch.object(loader,"get_next_batch",sampler.next_batch):
        manager.run()
    trainer.metric_writer.close()
    print("RUN_COMPLETE",args.target,flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("blind","out","store"):
        p.add_argument("--"+n,required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--threads",type=int,choices=(4,),default=4)
    p.add_argument("--target",required=True,type=int)
    p.add_argument("--resume",type=lambda x:Path(x).resolve())
    p.add_argument("--publish",action="store_true")
    run(p.parse_args())
