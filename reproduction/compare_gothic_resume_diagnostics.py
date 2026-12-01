"""Report all numeric differences without weakening the production equivalence gate."""
import sys
import math
import numpy as np
import torch
from pathlib import Path

def compare(a,b,path,diffs):
    if isinstance(a,torch.Tensor):
        a,b=a.rename(None),b.rename(None)
        if a.shape!=b.shape or a.dtype!=b.dtype:
            diffs.append((path,"shape/dtype mismatch")); return
        if not torch.equal(a,b):
            x,y=a.double(),b.double()
            d=(x-y).abs()
            diffs.append((path,dict(max_abs=d.max().item(),mean_abs=d.mean().item(),
                max_rel=(d/torch.maximum(x.abs(),y.abs()).clamp_min(1e-12)).max().item(),
                different=int((a!=b).sum()),numel=a.numel())))
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b): diffs.append((path,"array mismatch"))
    elif isinstance(a,dict):
        if a.keys()!=b.keys(): diffs.append((path,"keys mismatch"))
        for k in a.keys() & b.keys(): compare(a[k],b[k],path+"."+str(k),diffs)
    elif isinstance(a,(tuple,list)):
        if len(a)!=len(b): diffs.append((path,"length mismatch"))
        for i,(x,y) in enumerate(zip(a,b)): compare(x,y,path+"."+str(i),diffs)
    elif a!=b:
        diffs.append((path,repr((a,b))[:300]))

root=Path(sys.argv[1])
for x,y,step in [("continuous","repeat",101),("continuous","split",101),
                 ("continuous","repeat",102),("continuous","split",102)]:
    a,b=[torch.load(root/("diag-"+p)/f"checkpoint-{step}-post_step.pt",map_location="cpu") for p in (x,y)]
    print("DIAG_COMPARE",x,y,step,flush=True)
    for key in ("model","optimizer","schedule","counters","rng","pending","eval_batches","accum"):
        differences=[]
        compare(a[key],b[key],key,differences)
        print("DIAG_DIFF",key,"count",len(differences),differences[:50],flush=True)
