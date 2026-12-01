"""Blind inference for the iterative flow stage (no labels)."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from linear_b_adapter import initialize,predict,SCHEDULE
from linear_b_benchmark import read_json,write_json,sha

blind,ckpt,out = map(Path,sys.argv[1:])
manager,identity = initialize(SimpleNamespace(blind=blind,out=out,threads=4))
digest=sha(ckpt)
state=torch.load(ckpt,map_location="cpu")
assert state["identity"]==identity and state["phase"]=="post_step"
manager.model.load_state_dict(state["model"],strict=True)
for k in SCHEDULE:
    setattr(manager.trainer,k,state["schedule"][k])
train=read_json(blind/"train.json")
words=sorted(random.Random(20261201).sample(train,round(len(train)*.10)))
scores={}
predict(manager,identity,words,full_ranks=dict.fromkeys(words,[]),score_rows=scores,score_limit=None)
assert sha(ckpt)==digest
ids={s:i for i,s in enumerate(identity["source_ids"])}
rows={",".join(str(ids[s]) for s in w):scores.get(w,[]) for w in words}
write_json(out/"flow-input.json",dict(rows=rows,reference_ids=identity["reference_ids"],checkpoint=digest))
