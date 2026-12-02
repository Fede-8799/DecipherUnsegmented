"""50-update exact-state validation of retained graphs on both live 10% schedules."""
import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from benchmark_linear_b_10pct import install, compare, rss
from linear_b_benchmark import sha

LIMIT_KIB = 12 * 1024 * 1024

def worker(a):
    from mit2019.run import prepare_model
    from mit2019.training import FlowTraining, Schedule
    saved = torch.load(a.checkpoint, map_location="cpu")
    status = json.loads((a.checkpoint.parent/"status.json").read_text())
    assert sha(a.checkpoint) == status["checkpoint_sha256"]
    state = saved["trainer"]
    schedule = Schedule(**state["schedule"])
    assert schedule.lag_mode == a.variant
    assert schedule.rounds * schedule.epochs_per_round == 3000
    assert state["updates"] == status["updates"]
    out = a.out/a.mode
    out.mkdir(parents=True, exist_ok=False)
    args = SimpleNamespace(blind=a.blind, out=out, seed=74824, threads=4,
                           band=20, norm_ratio=.2, edit_penalty=3.5)
    model, glyphs, lengths, identity = prepare_model(args)
    assert identity == saved["identity"]
    trainer = FlowTraining(model, glyphs, lengths, identity["ipa_forms"], schedule, args.seed)
    trainer.load_state_dict(state)
    if a.mode == "retained":
        install("retained")
    start = trainer.updates
    timings = []
    flow_times = []
    while trainer.updates < start+50:
        t = time.perf_counter()
        if trainer.epochs_done == schedule.epochs_per_round:
            trainer._update_flow()
            flow_times.append(time.perf_counter()-t)
            torch.save(trainer.state_dict(),out/("round-%d.pt"%trainer.rounds_done))
        else:
            prior = trainer.updates
            trainer._update()
            assert trainer.updates == prior+1
            timings.append(time.perf_counter()-t)
        print("VALIDATION_PROGRESS",a.variant,a.mode,trainer.updates,trainer.rounds_done,flush=True)
    torch.save(trainer.state_dict(),out/"final.pt")
    result = dict(variant=a.variant,mode=a.mode,start=start,end=trainer.updates,
                  update_seconds=timings,flow_seconds=flow_times,
                  median_seconds=statistics.median(timings),
                  total_seconds=sum(timings)+sum(flow_times),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))

def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    report = {"variant":a.variant,"checkpoint_sha256":sha(a.checkpoint),"passed":False}
    try:
        for mode in ("baseline","retained"):
            command=[sys.executable,__file__,"--mode",mode,"--variant",a.variant,
                     "--blind",str(a.blind),"--checkpoint",str(a.checkpoint),"--out",str(a.out)]
            log=a.out/(mode+".log")
            with log.open("w") as f:
                proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    if rss(proc.pid)>LIMIT_KIB:
                        proc.kill()
                        proc.wait()
                        raise RuntimeError("Memory guard exceeded: "+mode)
                    time.sleep(.5)
                if proc.wait():
                    raise RuntimeError(mode+" failed: "+log.read_text()[-3000:])
            report[mode]=json.loads((a.out/mode/"metrics.json").read_text())
        baseline, retained = a.out/"baseline", a.out/"retained"
        names={p.name for p in baseline.glob("*.pt")}
        assert names=={p.name for p in retained.glob("*.pt")}
        report["comparisons"]={}
        for name in sorted(names):
            c=compare(torch.load(retained/name,map_location="cpu"),
                      torch.load(baseline/name,map_location="cpu"))
            report["comparisons"][name]=c
        report["speedup"]=report["baseline"]["median_seconds"]/report["retained"]["median_seconds"]
        report["passed"]=all(x["bitwise"] and x["strict_nonfloat"] for x in report["comparisons"].values())
        assert report["passed"], "Exact-state validation failed"
    finally:
        (a.out/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("baseline","retained"))
    p.add_argument("--variant",choices=("lag1","lag2"),required=True)
    for key in ("blind","checkpoint","out"):
        p.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.mode: worker(a)
    else: main(a)
