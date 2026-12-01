"""Strict comparison of continuous and split checkpoint continuations."""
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
for key in ("version", "variant", "manifest", "step", "phase", "model", "optimizer",
            "schedule", "counters", "rng", "pending", "eval_batches", "threads"):
    compare(a[key], b[key], key)
compare({m[0]: m[1:] for m in a["accum"]}, {m[0]: m[1:] for m in b["accum"]}, "accum")
print("RESUME_EQUIVALENCE_PASS: 100->102 equals 100->101->102 in model, optimizer, RNG, sampler, counters and metrics", flush=True)
