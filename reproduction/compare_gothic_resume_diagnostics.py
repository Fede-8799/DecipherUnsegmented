"""Report all numeric differences without weakening the production equivalence gate."""
import sys
import math
import numpy as np
import torch
from pathlib import Path

def walk_diffs(a,b,path="",out=None):
    if out is None:
        out=[]
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype:
            out.append((path,"tensor shape/dtype mismatch")); return out
        x,y=a.rename(None).double(),b.rename(None).double()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            out.append((path,"nonfinite tensor")); return out
        if not torch.equal(a.rename(None),b.rename(None)):
            delta=(x-y).abs()
            out.append((path,{"max_abs":float(delta.max()),"mean_abs":float(delta.mean()),
                "rms_abs":float((delta.square().mean()).sqrt()),"max_rel":float((delta/torch.maximum(x.abs(),y.abs()).clamp_min(1e-12)).max()),
                "different":int((a.rename(None)!=b.rename(None)).sum()),"numel":a.numel()}))
    elif isinstance(a,np.ndarray):
        if not isinstance(b,np.ndarray) or not np.array_equal(a,b): out.append((path,"array mismatch"))
    elif isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys(): out.append((path,"dict keys/type mismatch")); return out
        for k in a: walk_diffs(a[k],b[k],path+"."+str(k),out)
    elif isinstance(a,(tuple,list)):
        if not isinstance(b,type(a)) or len(a)!=len(b): out.append((path,"sequence length/type mismatch")); return out
        for i,(x,y) in enumerate(zip(a,b)): walk_diffs(x,y,path+"."+str(i),out)
    elif a!=b:
        out.append((path,repr((a,b))[:300]))
    return out

def exact(a,b,key):
    differences=walk_diffs(a,b,key)
    if differences: raise AssertionError(f"EXACT_STATE_MISMATCH {differences[:20]}")

def tensor_summary(a,b):
    diffs=walk_diffs(a,b)
    structural=[(p,v) for p,v in diffs if not isinstance(v,dict)]
    if structural: raise AssertionError(f"MODEL_STRUCTURE_MISMATCH {structural[:20]}")
    tensors=[(p,v) for p,v in diffs if isinstance(v,dict)]
    if len(tensors)==0:
        return {"tensor_count":0,"max_abs":0.0,"mean_abs":0.0,"rms_abs":0.0,"max_rel":0.0,"different":0,"numel":0}
    # Per tensor metrics plus global element-weighted means/RMS and observed max.
    total=0; sum_abs=0.0; sum_sq=0.0; max_abs=0.0; max_rel=0.0; different=0
    for _,v in tensors:
        total+=v["numel"]; sum_abs+=v["mean_abs"]*v["numel"]; sum_sq+=v["rms_abs"]**2*v["numel"]
        max_abs=max(max_abs,v["max_abs"]); max_rel=max(max_rel,v["max_rel"]); different+=v["different"]
    return {"tensor_count":len(tensors),"max_abs":max_abs,"mean_abs":sum_abs/total,"rms_abs":(sum_sq/total)**0.5,
            "max_rel":max_rel,"different":different,"numel":total,
            "by_tensor":{p:v for p,v in tensors}}

def compare_checkpoints(a,b,label):
    assert a["step"]==b["step"], (label,"step mismatch",a["step"],b["step"])
    if a["manifest"]!=b["manifest"] or a["variant"]!=b["variant"]:
        raise AssertionError((label,"scientific input/configuration mismatch"))
    # Collect every exact-state mismatch, but never accept one.
    exact_errors=[]
    for key in ("version","variant","manifest","step","phase","optimizer","schedule","counters","rng","pending","eval_batches"):
        differences=walk_diffs(a[key],b[key],key)
        if differences: exact_errors.extend(differences[:20])
    assert a["threads"] in (2,4) and b["threads"] in (2,4), (label,"invalid thread provenance")
    if "continuous/2 vs continuous/4" not in label:
        exact(a["threads"],b["threads"],"threads")
    metric_diffs=walk_diffs({m[0]:m[1:] for m in a["accum"]},{m[0]:m[1:] for m in b["accum"]},"accum")
    return {"label":label,"step":a["step"],"model":tensor_summary(a["model"],b["model"]),
            "exact_state_pass":not exact_errors,"exact_state_errors":exact_errors,
            "metrics_equal":not metric_diffs,"metric_differences":metric_diffs[:20]}


root=Path(sys.argv[1])
all_results=[]
failed=[]
for step in (110,125,150):
    same_thread=[]
    for threads in (2,4):
        for run_a,run_b in (("continuous","split"),):
            a,b=[torch.load(root/f"diag-{run}-{threads}"/f"checkpoint-{step}-post_step.pt",map_location="cpu")
                 for run in (run_a,run_b)]
            result=compare_checkpoints(a,b,f"{run_a}/{threads} vs {run_b}/{threads}")
            print("NUMERICAL_COMPARISON",result,flush=True)
            same_thread.append(result)
            all_results.append(result)
            if not result["exact_state_pass"]:
                failed.append(f"same-thread exact state: {threads} threads step={step}")
    a=torch.load(root/f"diag-continuous-2/checkpoint-{step}-post_step.pt",map_location="cpu")
    b=torch.load(root/f"diag-continuous-4/checkpoint-{step}-post_step.pt",map_location="cpu")
    cross=compare_checkpoints(a,b,"continuous/2 vs continuous/4")
    envelope=max(r["model"]["max_abs"] for r in same_thread)
    tolerance=max(2.0*envelope,1e-12)
    passed=(cross["exact_state_pass"] and all(r["exact_state_pass"] for r in same_thread)
            and math.isfinite(cross["model"]["max_abs"]) and cross["model"]["max_abs"]<=tolerance)
    report={"step":step,"same_thread_resume_envelope_max_abs":envelope,
            "empirical_weight_tolerance_max_abs":tolerance,
            "cross_thread_max_abs":cross["model"]["max_abs"],
            "cross_thread_mean_abs":cross["model"]["mean_abs"],
            "cross_thread_rms_abs":cross["model"]["rms_abs"],
            "pass":passed,"cross_thread":cross}
    print("CROSS_THREAD_GATE",report,flush=True)
    if not passed:
        failed.append(f"cross-thread numerical/exact state step={step}")
if failed:
    raise SystemExit("DIAGNOSTIC_GATE_FAILED: " + "; ".join(failed))
print("DIAGNOSTIC_GATE_PASS: diagnostic only; scientific and production review still required",flush=True)
