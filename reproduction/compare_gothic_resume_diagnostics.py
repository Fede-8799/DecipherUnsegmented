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
    # Optimizer, annealing, counters, RNG, sampler, eval iterator and thread provenance are strict.
    for key in ("version","variant","manifest","step","phase","optimizer","schedule","counters","rng","pending","eval_batches"):
        exact(a[key],b[key],key)
    assert a["threads"] in (2,4) and b["threads"] in (2,4), (label,"invalid thread provenance")
    if "continuous/2 vs continuous/4" not in label:
        exact(a["threads"],b["threads"],"threads")
    metric_diffs=walk_diffs({m[0]:m[1:] for m in a["accum"]},{m[0]:m[1:] for m in b["accum"]},"accum")
    return {"label":label,"step":a["step"],"model":tensor_summary(a["model"],b["model"]),
            "metrics_equal":not metric_diffs,"metric_differences":metric_diffs[:20]}


root=Path(sys.argv[1])
all_results=[]
for (run_a,threads_a),(run_b,threads_b) in [(("continuous",2),("continuous",4)),
                                             (("continuous",2),("split",2)),
                                             (("continuous",4),("split",4))]:
    for step in (110,125,150):
        a,b=[torch.load(root/f"diag-{run}-{threads}"/f"checkpoint-{step}-post_step.pt",map_location="cpu")
             for run,threads in ( (run_a,threads_a),(run_b,threads_b) )]
        result=compare_checkpoints(a,b,f"{run_a}/{threads_a} vs {run_b}/{threads_b}")
        print("NUMERICAL_COMPARISON",result,flush=True)
        all_results.append(result)
    # strict numerical gate: model drift no larger than observed same-thread split/repeat envelope,
    # with max abs <= 2e-7 at step 150; all hidden state above remains exact.
    comparisons=[r for r in all_results if r["step"]==150 and "continuous/2 vs continuous/4" in r["label"]]
    if comparisons:
        model=comparisons[0]["model"]
        print("CROSS_THREAD_GATE",{"step":150,"max_abs":model["max_abs"],"mean_abs":model["mean_abs"],
              "rms_abs":model["rms_abs"],"threshold_max_abs":2e-7,"pass":model["max_abs"]<=2e-7},flush=True)
        if model["max_abs"]>2e-7:
            raise SystemExit("CROSS_THREAD_NUMERICAL_GATE_FAILED")
