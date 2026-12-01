import sys
from pathlib import Path
import numpy as np
import torch

def compare(a, b, path):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a.rename(None), b.rename(None)), path + ": tensor mismatch"
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for key in a:
            compare(a[key], b[key], path + "." + str(key))
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, type(a)) and len(a) == len(b), path
        for index, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "." + str(index))
    else:
        assert a == b, path + ": value mismatch"


a,b = [torch.load(Path(p),map_location="cpu") for p in sys.argv[1:]]
assert a["step"] == b["step"] and a["step"] > 0
print("DIAGNOSTIC_PAIR",sys.argv[1],sys.argv[2],"step",a["step"],flush=True)
for key in ("version","variant","identity","step","phase","threads","optimizer","schedule","counters","rng","pending","eval_batches"):
    compare(a[key],b[key],key)
assert a["model"].keys() == b["model"].keys()
maximum = 0.0
squares = 0.0
count = 0
for key,x in a["model"].items():
    y = b["model"][key]
    assert x.dtype == y.dtype and x.shape == y.shape,key
    x,y = x.rename(None).double(),y.rename(None).double()
    assert torch.isfinite(x).all() and torch.isfinite(y).all(),key
    d = (x-y).abs()
    maximum = max(maximum,float(d.max()) if d.numel() else 0.)
    squares += float(d.square().sum())
    count += d.numel()
print(f"RESUME_WEIGHTS max_abs={maximum:.12g} rms={(squares/max(count,1))**.5:.12g}",flush=True)
ma,mb = [{m[0]:m[1:] for m in s["accum"]} for s in (a,b)]
assert ma.keys() == mb.keys()
for key in ma:
    compare(ma[key][2],mb[key][2],key+".report_mean")
    for x,y in zip(ma[key][:2],mb[key][:2]):
        if x is None or y is None:
            assert x is None and y is None
            continue
        x,y = torch.as_tensor(x).rename(None),torch.as_tensor(y).rename(None)
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        print("METRIC_DELTA",key,float((x.double()-y.double()).abs().max()))
print("EXACT_STATE_PASS optimizer schedule counters RNG sampler and identity",flush=True)
# Frozen before independent verification: twice the largest observed drift
# in diagnostic run 46668765893, at step 20, both metrics.
MAX_ABS = 7.45058059692e-7
MAX_RMS = 1.75e-9
rms = (squares/max(count,1))**.5
assert maximum <= MAX_ABS, ("absolute weight drift", maximum, MAX_ABS)
assert rms <= MAX_RMS, ("RMS weight drift", rms, MAX_RMS)
print("LINEAR_B_NUMERICAL_GATE_PASS", maximum, rms, flush=True)
