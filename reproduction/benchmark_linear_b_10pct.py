"""Isolated timing of the existing blind 10%-3000 Lag1 run, from its step-50 checkpoint."""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

MODES = ("baseline", "invariants", "vectorized", "retained", "combined")
UPDATES = 3
RSS_LIMIT_KIB = 12 * 1024 * 1024

def install(mode):
    import mit2019.native as native
    from mit2019.training import FlowTraining
    from mit2019.objective import flow_objective
    cache = {}
    use_cache = mode in ("invariants", "combined")
    vector = mode in ("vectorized", "combined")
    def positions(sub, glyphs, lengths):
        key = (tuple(lengths.tolist()), glyphs.shape[1], str(glyphs.device),
               str(sub.device), sub.dtype)
        if not use_cache or key not in cache:
            mask = torch.arange(glyphs.shape[1], device=glyphs.device)[None, :] < lengths[:, None]
            assert bool(mask.any(dim=1).all())
            coords = torch.arange(glyphs.shape[1], device=sub.device, dtype=sub.dtype)
            if use_cache:
                cache[key] = mask, coords
        else:
            mask, coords = cache[key]
        if vector:
            # [vocab, known_position, span, source_position]; retain last-axis reduction.
            logits = -sub[:, :, glyphs]
            probs = logits.masked_fill(~mask[None, None, :, :], float("-inf")).softmax(-1)
            return (probs * coords).sum(-1).transpose(1, 2).contiguous()
        values = []
        for t in range(sub.shape[1]):
            logits = -sub[:, t, glyphs]
            probs = logits.masked_fill(~mask[None, :, :], float("-inf")).softmax(-1)
            values.append((probs * coords).sum(-1))
        return torch.stack(values, dim=-1)
    if use_cache or vector:
        native.expected_positions = positions
    if mode in ("retained", "combined"):
        def retained(self, columns, flow):
            # Same per-block forward and backward order, same objective and RNG.
            # Keep each graph instead of repeating the first forward pass.
            blocks = list(self._score_blocks())
            logs = torch.cat([p.log_probs.detach() for p in blocks]).requires_grad_()
            alignment = torch.cat([p.source_penalties.detach() for p in blocks]).sum().requires_grad_()
            loss, nll, reg = flow_objective(logs[:, columns], flow.to(logs), alignment)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite objective")
            score_gradient, penalty_gradient = torch.autograd.grad(loss, (logs, alignment))
            offset = 0
            for part in blocks:
                end = offset + len(part.log_probs)
                torch.autograd.backward((part.log_probs, part.source_penalties.sum()),
                                        (score_gradient[offset:end], penalty_gradient))
                offset = end
            return loss, nll, reg
        FlowTraining._differentiate_objective = retained

def worker(a):
    from mit2019.run import prepare_model
    from mit2019.training import FlowTraining, Schedule
    from linear_b_long_10pct import check
    out = a.out / a.mode
    out.mkdir(parents=True, exist_ok=False)
    check(a.checkpoint.parent, a.blind, 50)
    saved = torch.load(a.checkpoint, map_location="cpu")
    args = SimpleNamespace(blind=a.blind, out=out, seed=74824, threads=4,
                           band=20, norm_ratio=.2, edit_penalty=3.5)
    model, glyphs, lengths, identity = prepare_model(args)
    assert identity == saved["identity"]
    trainer = FlowTraining(model, glyphs, lengths, identity["ipa_forms"],
                           Schedule(**saved["trainer"]["schedule"]), args.seed)
    trainer.load_state_dict(saved["trainer"])
    assert trainer.schedule.lag_mode == "lag1"
    assert trainer.schedule.rounds * trainer.schedule.epochs_per_round == 3000
    # Advance the existing round boundary identically before timing the M-step.
    # This excludes the common reset and any solver tie from the isolated test.
    if trainer.epochs_done == trainer.schedule.epochs_per_round:
        trainer._update_flow()
    install(a.mode)
    timings = []
    start_cpu = time.process_time()
    for _ in range(UPDATES):
        before = trainer.updates
        t = time.perf_counter()
        trainer._update()
        timings.append(time.perf_counter() - t)
        assert trainer.updates == before + 1
        print("BENCHMARK", a.mode, trainer.updates, timings[-1], flush=True)
    metrics = dict(mode=a.mode, updates=trainer.updates, seconds=timings,
                   median_seconds=statistics.median(timings),
                   cpu_seconds=time.process_time()-start_cpu,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    torch.save(trainer.state_dict(), out/"state.pt")
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2))

def compare(actual, expected):
    result = dict(bitwise=True, strict_nonfloat=True, float_close=True,
                  max_abs=0.0, float_tensor_count=0, differences=[])
    def fail(path, field):
        result[field] = False
        result["bitwise"] = False
        if len(result["differences"]) < 30:
            result["differences"].append(str(path))
    def walk(x, y, path):
        if type(x) is not type(y):
            fail(path, "strict_nonfloat"); return
        if isinstance(x, dict):
            if x.keys() != y.keys():
                fail(path, "strict_nonfloat"); return
            for k in x: walk(x[k], y[k], path+(k,))
        elif isinstance(x, (list, tuple)):
            if len(x) != len(y):
                fail(path, "strict_nonfloat"); return
            for i,(v,w) in enumerate(zip(x,y)): walk(v,w,path+(i,))
        elif isinstance(x, np.ndarray):
            if x.dtype != y.dtype or not np.array_equal(x,y):
                fail(path,"strict_nonfloat")
        elif isinstance(x, torch.Tensor):
            if x.shape!=y.shape or x.dtype!=y.dtype:
                fail(path,"strict_nonfloat"); return
            if torch.equal(x,y): return
            result["bitwise"]=False
            # Flow, RNG, sampler, counters and all other non-model state remain exact.
            if not x.is_floating_point() or path[0] not in ("model","optimizer"):
                fail(path,"strict_nonfloat"); return
            result["float_tensor_count"]+=1
            if x.numel():
                result["max_abs"]=max(result["max_abs"], float((x.double()-y.double()).abs().max()))
            if not torch.allclose(x,y,rtol=1e-6,atol=1e-7):
                fail(path,"float_close")
        elif x != y:
            fail(path,"strict_nonfloat")
    walk(actual,expected,())
    return result

def rss(pid):
    try:
        for line in Path("/proc/%s/status"%pid).read_text().splitlines():
            if line.startswith("VmRSS:"): return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0

def orchestrate(a):
    a.out.mkdir(parents=True,exist_ok=False)
    report=[]
    for mode in MODES:
        command=[sys.executable,__file__,"--mode",mode,"--blind",str(a.blind),
                 "--checkpoint",str(a.checkpoint),"--out",str(a.out)]
        log=a.out/(mode+".log")
        killed=False
        with log.open("w") as f:
            proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if rss(proc.pid)>RSS_LIMIT_KIB:
                    proc.kill(); killed=True; break
                time.sleep(.25)
            rc=proc.wait()
        print("MODE_COMPLETE",mode,rc,"memory_limit",killed,flush=True)
        if rc:
            print(log.read_text()[-3000:],flush=True)
            report.append(dict(mode=mode,error="12 GiB memory guard" if killed else "exit %s"%rc))
            if mode=="baseline": break
            continue
        m=json.loads((a.out/mode/"metrics.json").read_text())
        if mode!="baseline":
            base=report[0]
            m["speedup"]=base["median_seconds"]/m["median_seconds"]
            m["comparison"]=compare(torch.load(a.out/mode/"state.pt",map_location="cpu"),
                                     torch.load(a.out/"baseline"/"state.pt",map_location="cpu"))
        report.append(m)
        print(json.dumps(m),flush=True)
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    if not report or "error" in report[0]: raise RuntimeError("Baseline failed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES)
    for key in ("blind","checkpoint","out"):
        p.add_argument("--"+key,required=True,type=lambda s: Path(s).resolve())
    a=p.parse_args()
    if a.mode: worker(a)
    else: orchestrate(a)
