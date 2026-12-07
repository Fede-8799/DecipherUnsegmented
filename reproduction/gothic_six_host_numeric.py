"""Six-host native Gothic numerical experiment, with a separate serial trajectory.
All ranks execute the SAME stochastic forward; sentence-loss VJPs are partitioned.
This deliberately tests gradient reduction, not forward-compute speedup.
The only optimizer is the native SGD; no Adam state or shadow updates.
"""
import copy
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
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
from xib.training.trainer import ExtractTrainer
from run_gothic_full_native import (ResumableSampler, detached, rng_state,
    restore_rng, count_prefix_hits, atomic_json)
from gothic_span_pilot_eval import observe_blind_c
from gothic_six_host_cleanup import TransportCleanup

RANK = int(os.environ["RANK"])
WORLD = 6
MODE = os.environ["MODE"]
START = int(os.environ["START"])
STOP = int(os.environ["STOP"])
STEPS = 4200
ROOT = Path(os.environ["GOTHIC_ROOT"]).resolve()
OUT = Path(os.environ["GOTHIC_OUT"]).resolve()
EX = OUT / "exchange"
EX.mkdir(parents=True, exist_ok=True)
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
TRANSPORT = str(Path(__file__).with_name("gothic_six_host_exchange.cjs"))
SCHEDULE = ("bij_reg", "ent_reg", "global_baseline", "temperature",
            "pr_hyper", "context_weight", "er", "ins_del_cost")
COUNTERS = ("round", "total_step", "check", "eval", "save")
ATOL, RTOL = 1e-6, 1e-5
assert 0 <= START < STOP <= STEPS and STOP-START == 100 and START % 100 == 0
assert MODE in ("distributed", "serial") and 0 <= RANK < WORLD
assert MODE != "serial" or RANK == 0

def exchange(command, key, path):
    subprocess.run(["node", TRANSPORT, command, key, str(path)], check=True)

def send(key, payload):
    folder = EX / ("send-" + key)
    folder.mkdir(exist_ok=True)
    p = folder / "packet.pt"
    torch.save(payload, p)
    try:
        exchange("send", key, p)
    finally:
        p.unlink(missing_ok=True)

def receive(key):
    folder = EX / ("recv-" + key)
    folder.mkdir(exist_ok=True)
    p = folder / "packet.pt"
    try:
        exchange("receive", key, folder)
        return torch.load(p, map_location="cpu")
    finally:
        p.unlink(missing_ok=True)

def plain(t):
    return t.detach().rename(None).cpu().clone()

def snapshot(params):
    return [plain(p) for p in params]

def grads(params):
    return [torch.zeros_like(p.detach().rename(None)) if p.grad is None
            else plain(p.grad) for p in params]

def finite(tensors):
    assert all(torch.isfinite(t).all().item() for t in tensors), "Non-finite state"

def compare(a, b):
    assert len(a) == len(b)
    outside = total = 0
    max_abs = max_scaled = 0.
    for x, y in zip(a, b):
        assert x.shape == y.shape
        d = (x.double()-y.double()).abs()
        bound = ATOL + RTOL*y.double().abs()
        outside += int((d > bound).sum())
        total += d.numel()
        if d.numel():
            max_abs = max(max_abs, float(d.max()))
            max_scaled = max(max_scaled, float((d/bound).max()))
    return dict(outside=outside, total=total, max_abs=max_abs,
                max_scaled=max_scaled, tolerance_pass=(outside==0))

def sliced_sum(x, rank):
    names = x.names
    axis = names.index("batch") if "batch" in names else 0
    x = x.rename(None).transpose(0, axis)
    return x[rank::WORLD].sum()

def packet_key(step, suffix):
    return "s%04d-%s" % (step, suffix)

def checkpoint_key():
    return "block-%04d-%s" % (START, MODE)

def log(obj):
    print("GOTHIC_NUMERIC " + json.dumps(obj, sort_keys=True), flush=True)
    with (OUT / "numeric.jsonl").open("a") as f:
        f.write(json.dumps(obj, sort_keys=True)+"\n")

def run():
    manifest = json.loads((ROOT/"sample/manifest.json").read_text())
    corpus = ROOT/"sample/train_10pct.tsv"
    vocab = ROOT/"independent/pgm.stems"
    for p, key in [(corpus,"train_sha256"),(vocab,"vocabulary_sha256")]:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest[key]
    assert manifest["provenance"] == "independent_replication"
    assert manifest["seed"] == 20261130 and manifest["total_sentences"] == 3879
    assert manifest["train_sentences"] == 388 and .099 < manifest["train_fraction"] < .101
    sys.argv[1:] = ["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),
        "--log_dir",str(OUT/"model-log"),"--char_per_batch","400","--accum_gradients","1",
        "--eval_interval","100","--check_interval","100","--no_save_alignment",
        "--bij_reg_hyper",str(100 if START < 2000 else 10),"--random_seed","83017",
        "--num_steps",str(STEPS),"--optim_cls","sgd"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    assert g.optim_cls == "sgd" and g.dropout == .5
    assert g.char_per_batch == 400 and g.accum_gradients == 1
    assert g.pr_mode == "barrier" and not g.top_only
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert g.num_steps == STEPS and g.num_rounds == 1 and g.inference_mode == "old"
    manager = ExtractManager()
    trainer = manager.trainer
    loader = manager.dl_reg[trainer.tracker.tasks[0]]
    sampler = ResumableSampler(loader)
    sampler.validate()
    named = list(trainer.model.named_parameters())
    params = [p for _,p in named]
    names = [n for n,_ in named]
    assert len(params)>0 and all(p.requires_grad for p in params)
    eval_original = manager.evaluator.evaluate
    annotate = manager.evaluator._get_annotations_for_batch
    counts, blind, history = {}, {}, {}
    original_step = trainer.train_one_step
    reference = {}
    schedule = {}

    def annotations(model_ret, batch):
        records = annotate(model_ret, batch)
        count_prefix_hits(records,model_ret.extracted.matches.raw_ll,
            manager.evaluator.vocab,g.min_word_length,(1,5,10),counts)
        observe_blind_c(records,model_ret,batch,manager.evaluator.vocab,g.min_word_length,blind)
        return records

    def evaluate(stage):
        for c in (counts,blind):
            c.clear(); c.update({k:0 for k in ("gold",1,5,10)})
        result = eval_original(stage)
        assert counts["gold"] == blind["gold"] > 0
        history[stage] = dict(prefix={str(k):counts[k]/counts["gold"] for k in (1,5,10)},
            audit_c={str(k):blind[k]/blind["gold"] for k in (1,5,10)},denominator=blind["gold"],
            scope="same 10% training sentences; transductive diagnostic")
        if RANK==0:
            print("GOTHIC_EVAL",MODE,stage,json.dumps(history[stage]),flush=True)
        return result

    def shared_state(step):
        return dict(step=step,model=trainer.model.state_dict(),
                    optimizer=trainer.optimizer.state_dict(),rng=rng_state(),
                    batch_digest=sampler.batch_digest.hex(),boot=BOOT)

    def accept_state(data,step):
        assert data["step"]==step and data["boot"]!=BOOT
        assert data["batch_digest"]==sampler.batch_digest.hex(), "Batch mismatch"
        trainer.model.load_state_dict(data["model"],strict=True)
        trainer.optimizer.load_state_dict(data["optimizer"])
        restore_rng(data["rng"])
        finite(snapshot(params))

    def backward(loss, self, ret, batch, metrics):
        step = self.global_step+1
        batchhash = sampler.batch_digest.hex()
        if RANK == 0:
            loss.backward(retain_graph=True)
            reference["grads"]=grads(params)
            self.optimizer.zero_grad()
        # Partition the native scalar loss's data terms along the sentence axis.
        # All ranks use the same full forward and global barrier decision.
        weight = float(metrics.marginal.weight)
        chars = float(batch.lengths.sum())
        ctc = ret.ctc_return
        local = -g.main_loss_hyper*sliced_sum(ctc.final_score,RANK)/weight
        local = local-g.l_pr_hyper*sliced_sum(ctc.expected_avg_log_probs,RANK)/weight
        if float(metrics.posterior_spans.mean) < float(self.er):
            local = local-self.pr_hyper*sliced_sum(ctc.expected_num_spans,RANK)/chars
            if RANK==0:
                local=local+self.pr_hyper*self.er
        if RANK==0:
            if not g.use_feature_aligner:
                local=local+metrics.weight.mean*g.wc_hyper
            for name,hyper in (("bij_reg",g.bij_reg_hyper),("variance",g.variance_hyper),
                               ("ent_k2l_reg",g.ent_reg_hyper),("ent_l2k_reg",g.ent_reg_hyper)):
                try:
                    local=local+getattr(metrics,name).mean*hyper
                except AttributeError:
                    pass
        local.backward()
        shard = grads(params)
        finite(shard)
        packet=dict(rank=RANK,boot=BOOT,step=step,batch_digest=batchhash,names=names,
            grads=shard,local_loss=float(local.detach()),full_loss=float(loss.detach()),
            rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            rows=len(range(RANK,int(batch.batch_size),WORLD)))
        if RANK!=0:
            send(packet_key(step,"g%d"%RANK),packet)
            return
        with ThreadPoolExecutor(max_workers=5) as pool:
            others=list(pool.map(lambda rank:receive(packet_key(step,"g%d"%rank)),range(1,WORLD)))
        all_packets=[packet]+others
        assert len({p["boot"] for p in all_packets})==WORLD, "Not six distinct hosts"
        for r,p in enumerate(all_packets):
            assert p["rank"]==r and p["step"]==step and p["names"]==names
            assert p["batch_digest"]==batchhash, "Different sampled batch"
            finite(p["grads"])
        agg=[sum((p["grads"][i] for p in all_packets[1:]),shard[i].clone()) for i in range(len(params))]
        finite(agg)
        reference.update(step=step,aggregate=agg,
            loss=float(loss.detach()),sum_local_loss=sum(p["local_loss"] for p in all_packets),
            rank_rows=[p["rows"] for p in all_packets],
            distinct_hosts=WORLD,rng_equal=len({p["rng"] for p in all_packets})==1,
            host_loss_max_delta=max(abs(p["full_loss"]-float(loss.detach())) for p in all_packets))
        for p,grad in zip(params,agg):
            p.grad=grad.clone()

    def clone_group(opt, originals, cloned):
        ids={id(p):i for i,p in enumerate(originals)}
        return [{**{k:v for k,v in group.items() if k!="params"},
            "params":[cloned[ids[id(p)]] for p in group["params"]]}
            for group in opt.param_groups]

    def new_shadow(opt):
        cloned=[torch.nn.Parameter(plain(p)) for p in params]
        groups=clone_group(opt,params,cloned)
        assert isinstance(opt,torch.optim.SGD)
        other=torch.optim.SGD(groups,**opt.defaults)
        other.load_state_dict(copy.deepcopy(opt.state_dict()))
        return cloned,other

    def shadow_update(pair, gradient):
        cloned, opt=pair
        with torch.no_grad():
            for p,c,gr in zip(params,cloned,gradient):
                c.copy_(p.detach().rename(None))
                c.grad=gr.clone()
        torch.nn.utils.clip_grad_norm_(cloned,g.max_grad_norm)
        opt.step()
        return snapshot(cloned)

    def install_backward():
        source=textwrap.dedent(inspect.getsource(ExtractTrainer.train_one_step))
        old="loss_per_split.backward()"
        assert source.count(old)==1,"Unexpected upstream trainer implementation"
        source=source.replace(old,"distributed_backward(loss_per_split, self, ret, batch, metrics)")
        ns=dict(ExtractTrainer.train_one_step.__globals__)
        ns["distributed_backward"]=backward
        exec(compile(source,"<native-distributed-backward>","exec"),ns)
        return ns["train_one_step"].__get__(trainer,type(trainer))

    def train(dl_reg):
        opt=trainer.optimizer
        original_optimizer_step=opt.step
        assert isinstance(opt,torch.optim.SGD)
        assert all(group.get("momentum",0)==0 for group in opt.param_groups)
        print("GOTHIC_OPTIMIZER_SGD",MODE,RANK,[(group["lr"],group.get("momentum",0)) for group in opt.param_groups],flush=True)
        if START:
            ck=Path(os.environ["GOTHIC_RESUME"])
            state=torch.load(ck,map_location="cpu")
            assert state["step"]==START and state["manifest"]==manifest and state["mode"]==MODE
            trainer.model.load_state_dict(state["model"],strict=True)
            opt.load_state_dict(state["optimizer"])
            for n,v in state["schedule"].items(): setattr(trainer,n,v)
            for n,v in state["counters"].items(): trainer.tracker[n]._pbar.count=v
            sampler.pending=state["pending"]
            sampler.batch_digest=bytes.fromhex(state["batch_digest"])
            manager.evaluator.dl.batch_sampler.idx_batches=state["eval_batches"]
            history.update(state["history"])
            accum=Metrics(*(Metric(n,v,w,report_mean=r) for n,v,w,r in state["accum"]))
            restore_rng(state["rng"])
        else:
            accum=Metrics()
            # Match the first native DataLoader iterator RNG draw.
            torch.empty((),dtype=torch.int64).random_()
        assert trainer.global_step==START
        if MODE=="distributed":
            key=packet_key(START,"block-initial")
            if RANK==0: send(key,shared_state(START))
            else: accept_state(receive(key),START)

        cleanup = TransportCleanup(TRANSPORT, START, RANK) if MODE=="distributed" and RANK==0 else None
        last_validated_step = START

        def step_wrapper(*args,**kwargs):
            nonlocal last_validated_step
            step=trainer.global_step+1
            if RANK!=0:
                accept_state(receive(packet_key(step,"updated")),step)
                return
            assert reference["step"]==step
            serial_sgd=shadow_update(new_shadow(opt),reference["grads"])
            ret=original_optimizer_step(*args,**kwargs)
            actual=snapshot(params)
            finite(actual)
            record={k:v for k,v in reference.items() if k not in ("grads","aggregate")}
            record.update(gradient=compare(reference["aggregate"],reference["grads"]),
                native_sgd_updated_weights=compare(actual,serial_sgd),
                optimizer="SGD",
                policy="warn_only_numeric_differences; protocol/nonfinite fatal")
            log(record)
            # Numerical tolerances are intentionally NOT asserted.
            send(packet_key(step,"updated"),shared_state(step))
            # All five gradient packets were received and validated in backward().
            # This proves every follower consumed the preceding shared state.
            last_validated_step = step
            cleanup.advance(step)
            return ret

        step_impl=install_backward() if MODE=="distributed" else original_step
        if MODE=="distributed": opt.step=step_wrapper
        try:
            while trainer.global_step < STOP:
                task=trainer.tracker.draw_task()
                assert dl_reg[task] is loader
                m=step_impl(loader)
                accum+=detached(m)
                trainer.update(trainer.main_tname)
                trainer.try_check(accum)
                ev=trainer.try_evaluate()
                trainer.try_save(ev)
                step=trainer.global_step
                print("GOTHIC_PROGRESS",MODE,RANK,step,STOP,flush=True)
                if RANK==0 and (step%25==0 or step==STOP):
                    state=dict(step=step,mode=MODE,manifest=manifest,model=trainer.model.state_dict(),
                        optimizer=opt.state_dict(),schedule={n:getattr(trainer,n) for n in SCHEDULE},
                        counters={n:trainer.tracker[n].value for n in COUNTERS},rng=rng_state(),
                        pending=sampler.pending,batch_digest=sampler.batch_digest.hex(),
                        eval_batches=manager.evaluator.dl.batch_sampler.idx_batches,history=history,
                        accum=[(m.name,m.value,m.weight if m.report_mean else None,m.report_mean) for m in accum],
                        optimizer_kind="SGD")
                    tmp=OUT/"checkpoint.tmp"
                    torch.save(state,tmp)
                    tmp.replace(OUT/"checkpoint.pt")
                    atomic_json(OUT/"metrics.json",dict(mode=MODE,step=step,history=history,
                        sample=manifest,seed=83017,world=WORLD if MODE=="distributed" else 1))
        finally:
            if MODE=="distributed": opt.step=original_optimizer_step
            if cleanup is not None: cleanup.close(last_validated_step)
    with patch.object(trainer,"train",train),patch.object(loader,"get_next_batch",sampler.next_batch), \
         patch.object(manager.evaluator,"evaluate",evaluate), \
         patch.object(manager.evaluator,"_get_annotations_for_batch",annotations):
        manager.run()
    trainer.metric_writer.close()
    print("GOTHIC_BLOCK_COMPLETE",MODE,RANK,STOP,flush=True)

if __name__=="__main__":
    run()
