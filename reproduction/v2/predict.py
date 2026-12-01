import sys
import math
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
if identity.get("v2", {}).get("features") == "pcvd":
    manager.model.eval()
    with torch.no_grad():
        emb = manager.model.get_known_unit_emb(manager.model.vocab).rename(None)
    ids = identity["known_unit_ids"]
    for unit in ("p", "t", "k"):
        distance = (emb[ids.index(unit)] - emb[ids.index(unit + "ʰ")]).norm().item()
        assert distance > 0 and math.isfinite(distance), (unit, distance)
        print("ASPIRATION", unit, distance)
words = read_json(blind / "dev.json")
full = dict.fromkeys(words, [])
start = time.monotonic()
native = predict(manager, identity, words, full_ranks=full)
elapsed = time.monotonic() - start
assert sha(checkpoint) == digest
write_json(out / "ranks.json", dict(native=native, full=full, step=state["step"],
           checkpoint=digest, seconds=elapsed, words_per_second=len(words)/elapsed,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
