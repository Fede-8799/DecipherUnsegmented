"""Offline dev ceiling and label-free equal-emission control on the production DP."""
import io
import json
import math
import tempfile
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from frozen_flow.decide import decide
from frozen_flow.score import evaluate
from mit2019.run import build_model
from prepare_dev import DEV_LABELS
import hashlib


def go(root, out):
    from dev_misc import g
    from xib.model.extract_model import Costs
    archive=root/"artifacts/15849499321.zip"
    with zipfile.ZipFile(archive) as z:
        a=json.loads(z.read("axes.json"));raw=np.load(io.BytesIO(z.read("raw.npy")),allow_pickle=False)
    words,forms,aliases=[a[k] for k in ("words","forms","aliases")]
    dev=(root/"dev-labels.json").read_bytes()
    assert hashlib.sha256(dev).hexdigest()==DEV_LABELS
    labels=json.loads(dev);idx={s:k for k,group in enumerate(aliases) for s in group}
    # The frozen mask is preserved. Inject only synthetic logits into an offline oracle copy.
    oracle=np.where(np.isfinite(raw),-45.,-np.inf)
    for i,w in enumerate(words):
        for ref in labels[w]:
            j=idx[ref]
            if np.isfinite(raw[i,j]): oracle[i,j]=0.
    m,_=decide(oracle,a,46,74824)
    ev=evaluate(m,labels,46)
    local={m0:r["hits"] for m0,r in ev["full"].items()}
    sp=json.loads((root/"sample10/train.json").read_text())
    vocabulary=json.loads((root/"candidate_vocabulary.json").read_text())
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        args=SimpleNamespace(out=Path(tmp),band=20,threads=2,seed=74824,edit_penalty=3.5,norm_ratio=.2)
        model,_,_,vi,source_abc=build_model(args,sp,vocabulary)
        assert list(map(tuple,forms))==vi["ipa_forms"]
        model.eval()
        # All observed signs and the structural deletion receive equal emission probability.
        lengths=np.array([len(x) for x in forms])
        slens=sorted({len(w) for i,w in enumerate(words) if np.isfinite(raw[i]).any()})
        inp=torch.tensor(slens)
        spans=SimpleNamespace(starts=torch.zeros_like(inp).rename("viable"),lengths=inp.rename("viable"),
                              unit_id_seqs=torch.ones((len(inp),max(slens)),dtype=torch.long).rename("viable","len_w"))
        costs=torch.full((len(forms),max(lengths),len(source_abc)),math.log(len(source_abc)))
        c=Costs(costs.rename("vocab","length","lost_unit"),(costs+3.5).rename("vocab","length","lost_unit"),None)
        scores=model._get_matches(c,spans,torch.LongTensor(lengths).rename("vocab")).ll.rename(None).T.numpy()
        best=[];shortest=[];tie_counts=[];length_profile={}
        for i,w in enumerate(words):
            if not np.isfinite(raw[i]).any():continue
            s=scores[slens.index(len(w))]; good=np.isclose(s,s.max(),atol=1e-6,rtol=0)
            best.append(float(lengths[good].mean()));tie_counts.append(int(good.sum()))
            length_profile[str(len(w))]=sorted(set(map(int,lengths[good])))
            shortest.append(min(lengths[idx[y]] for y in labels[w]))
    ret=dict(oracle_lexical_and_edit_hits=local,oracle_global=ev["comparison_on_same_words"]["global_flow"],
             oracle_assigned=ev["assigned"],eligible=int(np.isfinite(raw).any(1).sum()),n=len(words),
             uniform_top_candidate_lengths_by_glyph_length=length_profile,
             uniform_mean_top_length=float(np.mean(best)),uniform_median_top_length=float(np.median(best)),
             median_tied_candidates=float(np.median(tie_counts)),mean_shortest_gold_length=float(np.mean(shortest)))
    out.write_text(json.dumps(ret,indent=2)+"\n")


if __name__=="__main__":
    go(Path(sys.argv[1]),Path(sys.argv[2]))
