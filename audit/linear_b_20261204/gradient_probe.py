"""Frozen train-only derivative comparison, dropout disabled, no parameter update."""
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mit2019.objective import flow_objective
from mit2019.run import prepare_model


def gradients(model, signs, sizes, mode, flow):
    # Two objective components on exactly the same fixed batch and state.
    def blocks():
        for x, n in zip(signs.split(8), sizes.split(8)):
            yield model.score_words(x,n,mode)
    with torch.no_grad():
        base=torch.cat([b.log_probs for b in blocks()])
    var=base.detach().requires_grad_()
    _,nll,_=flow_objective(var,flow.to(var),var.new_zeros(()))
    coeff,=torch.autograd.grad(nll,var)
    denom=float(flow.sum())
    model.zero_grad(set_to_none=True)
    start=0
    for part in blocks():
        end=start+part.log_probs.size(0)
        part.log_probs.backward(coeff[start:end])
        start=end
    params=list(model.parameters())
    def vector():
        return torch.cat([p.grad.flatten().double() if p.grad is not None else
                          torch.zeros_like(p).flatten().double() for p in params])
    gnll=vector()
    model.zero_grad(set_to_none=True)
    reg=0.
    for part in blocks():
        penalty=.5*part.source_penalties.sum()/denom
        reg+=penalty.item()
        penalty.backward()
    greg=vector()
    return dict(nll=nll.item(),weighted_reg=reg,grad_nll=gnll.norm().item(),grad_weighted_reg=greg.norm().item(),
                cosine=torch.dot(gnll,greg).item()/(gnll.norm().item()*greg.norm().item()))


def main(root,out):
    rows=[];model=None
    with tempfile.TemporaryDirectory() as tmp:
        for arm,aid in [("D",15852854865),("lag1",15853859688)]:
            with zipfile.ZipFile(root/"artifacts"/(str(aid)+".zip")) as z:
                data=z.read("checkpoint.pt");assert hashlib.sha256(data).hexdigest()==json.loads(z.read("status.json"))["checkpoint_sha256"]
                state=torch.load(io.BytesIO(data),map_location="cpu")
            i,t=state["identity"],state["trainer"]
            if model is None:
                args={k:i[k] for k in ("seed","threads","band","edit_penalty","norm_ratio")}
                model,signs,sizes,actual=prepare_model(SimpleNamespace(blind=root/"sample10",out=Path(tmp),**args))
            assert actual==i
            model.load_state_dict(t["model"]);model.eval()
            vals=gradients(model,signs,sizes,t["schedule"]["lag_mode"],torch.from_numpy(t["flow"]))
            rows.append(dict(arm=arm,artifact=aid,step=t["updates"],**vals))
    out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
