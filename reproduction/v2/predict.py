import sys
import resource
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from linear_b_adapter import initialize, predict, SCHEDULE
from linear_b_benchmark import read_json, write_json, sha

blind, checkpoint, out = map(Path, sys.argv[1:])
digest = sha(checkpoint)
manager, identity = initialize(SimpleNamespace(blind=blind, out=out, threads=4))
state = torch.load(checkpoint, map_location="cpu")
assert state["identity"] == identity and state["phase"] == "post_step"
manager.model.load_state_dict(state["model"], strict=True)
for key in SCHEDULE:
    setattr(manager.trainer, key, state["schedule"][key])
words = read_json(blind / "dev.json")
full = dict.fromkeys(words, [])
start = time.monotonic()
native = predict(manager, identity, words, full_ranks=full)
elapsed = time.monotonic() - start
assert sha(checkpoint) == digest
write_json(out / "ranks.json", dict(native=native, full=full, step=state["step"],
           checkpoint=digest, seconds=elapsed, words_per_second=len(words)/elapsed,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
