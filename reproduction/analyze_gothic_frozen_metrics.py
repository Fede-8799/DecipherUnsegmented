"""Fixed-support comparison, no labels and no training."""
import json,math,sys,collections
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);steps=(2600,2800,3000)
spans=[json.loads((root/str(s)/"spans.json").read_text()) for s in steps]
vocabs=[json.loads((root/str(s)/"vocab.json").read_text()) for s in steps]
assert spans[0]==spans[1]==spans[2] and vocabs[0]==vocabs[1]==vocabs[2]
X=[np.load(root/str(s)/"scores.npz",allow_pickle=False)["scores"] for s in steps]
assert all(x.shape==(len(spans[0]),633) for x in X)
support=np.logical_and.reduce([np.isfinite(x) for x in X])
keep=support.sum(1)>=2
assert keep.any()
def ent(p):
    q=p[p>0];return float(-np.sum(q*np.log(q)))
def metrics(x,b,p,n):
    i=np.argsort(-x,kind="stable");j=np.argsort(-p,kind="stable")
    z=np.exp(x-x.max());z/=z.sum()
    def lme(v):
        m=v.max();return m+np.log(np.exp(v-m).mean())
    return {"best":float(x.max()/n),"gain_best_vs_2600":float((x.max()-b.max())/n),
     "gain_lme_vs_2600":float((lme(x)-lme(b))/n),"margin":float((x[i[0]]-x[i[1]])/n),
     "entropy":ent(z)/math.log(len(z)),"top1_softmax":float(z[i[0]]),
     "stable_top1":int(i[0]==j[0]),"top10_jaccard":len(set(i[:10])&set(j[:10]))/len(set(i[:10])|set(j[:10]))}
out={"scope":"unique novel orthographic substrings in independent Skeireins chunks, not annotated words; no gold or exact step-zero checkpoint","baseline_step":2600,"novel_span_count":len(keep),"matched_scored":int(keep.sum()),"chunks":len(set(s[0] for s,k in zip(spans[0],keep) if k)),"checkpoints":{}}
for ix,step in enumerate(steps):
    rows=[];hits=collections.Counter();freq=collections.Counter()
    for k in np.flatnonzero(keep):
        mask=support[k];x=X[ix][k,mask].astype(float);b=X[0][k,mask].astype(float);p=X[max(0,ix-1)][k,mask].astype(float)
        rows.append(metrics(x,b,p,spans[0][k][2]));hits[int(np.flatnonzero(mask)[x.argmax()])]+=1
        freq.update(spans[0][k][3])
    d={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    d["hub_share"]=max(hits.values())/len(rows)
    d["effective_candidates"]=math.exp(ent(np.array(list(hits.values()))/len(rows)))
    d["distinct_top1"]=len(hits)
    d["mean_common_candidates"]=float(support[keep].sum(1).mean())
    al=json.loads((root/str(step)/"alignment.json").read_text())
    A=np.asarray(al["matrices"]["known2lost"],float);ku=al["known_units"];lu=al["lost_units"]
    if A.shape==(len(ku),len(lu)) and np.isfinite(A).all() and (A>=0).all():
        ki=[i for i,s in enumerate(ku) if not s.startswith("<")];li=[i for i,s in enumerate(lu) if not s.startswith("<")]
        M=A[np.ix_(ki,li)];w=np.array([freq[lu[i]] for i in li],float)
        if w.sum()>0 and (M.sum(0)>0).all() and (M.sum(1)>0).all() and len(ki)>1:
            F=M/M.sum(1,keepdims=True);B=F/F.sum(0,keepdims=True)
            d["weighted_reciprocity"]=float(np.average(F.argmax(1)[B.argmax(0)]==np.arange(len(li)),weights=w))
            d["weighted_inverse_entropy"]=float(np.average([ent(B[:,j])/math.log(len(ki)) for j in range(len(li))],weights=w))
            d["phonetic_target_character_coverage"]=float(w.sum()/sum(freq.values()))
    out["checkpoints"][str(step)]=d
(root/"metrics.json").write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2))
print("GOTHIC_FROZEN_NOVEL_METRICS",json.dumps(out,sort_keys=True,allow_nan=False),flush=True)
