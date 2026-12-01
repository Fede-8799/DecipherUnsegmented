"""Fixed numerical weight bound; exact optimizer/RNG/sampler resume gate."""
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

a, b = [torch.load(Path(p), map_location="cpu") for p in sys.argv[1:]]
assert a["step"] == b["step"] == 102
assert a["threads"] == b["threads"] == 4
for key in ("version", "variant", "manifest", "step", "phase", "optimizer",
            "schedule", "counters", "rng", "pending", "eval_batches", "threads"):
    compare(a[key], b[key], key)
# Fixed before this run: twice the observed maximum same-thread error at step 110
# in successful same-host diagnostic run 46638269994, not fitted to this gate.
weight_atol = 0.00021946430206298828
assert a["model"].keys() == b["model"].keys(), "model keys"
maximum = 0.0
for key, x in a["model"].items():
    y = b["model"][key]
    assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor), key
    assert x.shape == y.shape and x.dtype == y.dtype, key
    x, y = x.rename(None).double(), y.rename(None).double()
    assert torch.isfinite(x).all() and torch.isfinite(y).all(), key
    delta = float((x-y).abs().max()) if x.numel() else 0.0
    maximum = max(maximum, delta)
    assert delta <= weight_atol, (key, delta, weight_atol)
# Accumulated reporting metrics were not bit-identical in the diagnostic.
# Keep structure exact and reject nonfinite values; report numeric differences.
ma, mb = {m[0]: m[1:] for m in a["accum"]}, {m[0]: m[1:] for m in b["accum"]}
assert ma.keys() == mb.keys(), "metric keys"
for key in ma:
    assert len(ma[key]) == len(mb[key]) == 3, key
    compare(ma[key][2], mb[key][2], key + ".report_mean")
    for i in (0, 1):
        x, y = ma[key][i], mb[key][i]
        if x is None or y is None:
            assert x is None and y is None, key
            continue
        x, y = torch.as_tensor(x).rename(None), torch.as_tensor(y).rename(None)
        assert x.shape == y.shape and x.dtype == y.dtype, key
        assert torch.isfinite(x).all() and torch.isfinite(y).all(), key
        delta = float((x.double()-y.double()).abs().max()) if x.numel() else 0.0
        print(f"RESUME_METRIC_DIFFERENCE {key}.{i} max_abs={delta:.9g}", flush=True)
print(f"RESUME_EQUIVALENCE_PASS: max_weight_abs={maximum:.9g} fixed_atol={weight_atol:.9g}; optimizer, RNG, sampler and counters exact", flush=True)
