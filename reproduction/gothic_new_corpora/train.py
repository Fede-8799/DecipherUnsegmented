"""Native Gothic 400x1 training on exact, unpaired 100-percent corpus views."""
import argparse
import shutil
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from dev_misc.arglib import set_argument
from dev_misc.trainlib import Metric, Metrics
from xib.aligned_corpus.char_set import CharSetFactory
from xib.aligned_corpus.corpus import Stem
from prepare import EXPECTED, gate
from run_gothic_full_native import (ResumableSampler, ExtractManager, LogTensor,
    initiate, parse_args, patch_named_tensors, reg, register_tensor_cls, restore_rng, rng_state,
    set_random_seeds, show_args, g)

SEED=83017
SCHEDULE=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper",
          "context_weight","er","ins_del_cost")
COUNTERS=("round","total_step","check","eval","save")

def main(a):
    inputs=gate(a.inputs,a.view)
    a.artifacts.mkdir(parents=True,exist_ok=True)
    vocab=a.inputs/"pgm.stems"
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(a.inputs/"engine.tsv"),
        "--vocab_path",str(vocab),"--log_dir",str(a.logs),
        "--char_per_batch","400","--accum_gradients","1","--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper","100",
        "--random_seed",str(SEED)]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    if os.environ.get("GOTHIC_DETERMINISTIC_CPU") == "1":
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    set_random_seeds(SEED)
    assert g.num_steps==3000 and g.num_rounds==1 and g.char_per_batch==400 and g.accum_gradients==1
    assert g.input_format=="text" and g.use_stem and g.inference_mode=="old"
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented or g.evaluate_only)
    forms=[Stem.from_saved_string(x).full_form for x in vocab.read_text(encoding="utf-8").splitlines()]
    CharSetFactory().get_char_set(forms,"pgm",False)
    manager=ExtractManager()
    trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    n=len(loader.dataset)
    expected_vocab_size = 633 if os.environ.get('GOTHIC_AUDIT_C_REFERENCE_VOCAB') == '1' else 557
    assert n==inputs["sequences"] and len(manager.model.vocab)==expected_vocab_size
    assert len(manager.evaluator.dl.dataset)==n
    sampler=ResumableSampler(loader)
    sampler.validate()
    def batch_fingerprint():
        state, pending = rng_state(), sampler.pending
        try:
            batches = [sampler.next_indices() for _ in range(12)]
        finally:
            restore_rng(state)
            sampler.pending = pending
        return hashlib.sha256(json.dumps(batches).encode()).hexdigest()

    def disallow_evaluate(*_args,**_kwargs):
        raise AssertionError("Evaluation is not enabled in these unpaired training jobs")
    def dump(stage,accum,metrics):
        payload=dict(version=2,protocol="gothic-new-full-native-400x1-unpaired-v1",inputs=inputs,
            step=stage,phase="post_train_step",seed=SEED,threads=a.threads,
            model=trainer.model.state_dict(),optimizer=trainer.optimizer.state_dict(),
            schedule={n:getattr(trainer,n) for n in SCHEDULE},bij_hyper=g.bij_reg_hyper,
            counters={n:trainer.tracker[n].value for n in COUNTERS},
            rng=rng_state(),pending=sampler.pending,next_batches=batch_fingerprint(),
            accum=[(m.name,m.value,m.weight if m.report_mean else None,m.report_mean) for m in accum])
        path=a.artifacts/"latest.pt"
        tmp=path.with_suffix(".tmp")
        torch.save(payload,tmp)
        tmp.replace(path)
        if os.environ.get("GOTHIC_AUDIT_C_REFERENCE_VOCAB") == "1" and stage % 100 == 0:
            shutil.copyfile(path,a.artifacts/f"checkpoint-{stage}.pt")
        status=dict(view=a.view,step=stage,seed=SEED,threads=a.threads,batch="400x1",
            data=inputs,bij_hyper=g.bij_reg_hyper,metrics=metrics,
            scientific_scope="unsupervised training; no labeled accuracy calculated")
        text=json.dumps(status,sort_keys=True,allow_nan=False)
        pending=a.artifacts/"status.tmp"
        pending.write_text(text+"\n",encoding="utf-8")
        pending.replace(a.artifacts/"status.json")
        with (a.artifacts/"checkpoints.jsonl").open("a",encoding="utf-8") as f:
            f.write(text+"\n")
        print("GOTHIC_FULL_CHECKPOINT",text,flush=True)

    def train(dl_reg):
        assert trainer.global_step==0
        set_argument("bij_reg_hyper",100.0,_force=True)
        accum=Metrics()
        if a.resume:
            state=torch.load(a.resume,map_location="cpu")
            assert state["version"]==2 and state["protocol"]=="gothic-new-full-native-400x1-unpaired-v1"
            assert state["inputs"]==inputs and state["seed"]==SEED and state["threads"]==a.threads
            assert state["phase"]=="post_train_step" and state["step"]==a.start
            assert state["bij_hyper"]==(100 if a.start<=2000 else 10)
            assert set(state["schedule"])==set(SCHEDULE) and set(state["counters"])==set(COUNTERS)
            trainer.model.load_state_dict(state["model"],strict=True)
            trainer.optimizer.load_state_dict(state["optimizer"])
            for name,value in state["schedule"].items():
                setattr(trainer,name,value)
            for name,value in state["counters"].items():
                trainer.tracker[name]._pbar.count=value
            sampler.pending=state["pending"]
            accum=Metrics(*(Metric(n,v,w,report_mean=r) for n,v,w,r in state["accum"]))
            set_argument("bij_reg_hyper",state["bij_hyper"],_force=True)
            restore_rng(state["rng"])
            assert trainer.global_step==a.start and batch_fingerprint()==state["next_batches"]
            print("GOTHIC_RESUME_GATE_PASS",a.start,state["next_batches"],flush=True)
        else:
            # The native DataLoader iterator consumes one torch RNG seed on first use.
            torch.empty((),dtype=torch.int64).random_()
        print("GOTHIC_UNPAIRED_TRAINING_GATE_PASS",a.view,n,expected_vocab_size,SEED,a.threads,flush=True)
        started=time.monotonic()
        for next_step in range(a.start+1,a.steps+1):
            if next_step==2001:
                set_argument("bij_reg_hyper",10.0,_force=True)
                print("BIJ_TRANSITION step=2000 100->10",flush=True)
            assert g.bij_reg_hyper==(100 if next_step<=2000 else 10)
            task=trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            metrics=trainer.train_one_step(loader)
            accum+=metrics
            trainer.update(trainer.main_tname)
            assert trainer.global_step==next_step
            trainer.try_check(accum)
            if next_step==1 or next_step%25==0 or next_step==a.steps:
                vals={name:float(getattr(metrics,name).mean) for name in
                      ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg")}
                assert all(map(math.isfinite,vals.values())),(next_step,vals)
                print("GOTHIC_FULL_PROGRESS",a.view,next_step,round(time.monotonic()-started,1),json.dumps(vals,sort_keys=True),flush=True)
                if next_step%100==0 or next_step==a.steps:
                    dump(next_step,accum,vals)
        assert trainer.global_step==a.steps
        print("GOTHIC_FULL_TRAINING_COMPLETE",a.view,a.steps,flush=True)

    with patch.object(trainer,"train",train), patch.object(loader,"get_next_batch",sampler.next_batch), \
         patch.object(trainer,"try_evaluate",disallow_evaluate), patch.object(trainer,"evaluate",disallow_evaluate):
        manager.run()
    trainer.metric_writer.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("view",choices=tuple(EXPECTED))
    for k in ("inputs","logs","artifacts"):p.add_argument(k,type=Path)
    p.add_argument("--threads",type=int,default=4,choices=(1,4))
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--resume",type=Path)
    a=p.parse_args()
    assert 0<=a.start<a.steps<=3000 and bool(a.resume)==bool(a.start)
    if a.resume:
        assert a.resume.resolve()!=(a.artifacts/"latest.pt").resolve()
    main(a)
