"""Pre-registered descriptive scoring; no training or language labels used.
Compare exactly matched unseen target forms; split calibration and final test.
"""
import argparse, collections, csv, json, math
from pathlib import Path
import numpy as np

def load(root,step):
    with np.load(root/f"scores-{step}.npz",allow_pickle=False) as z:
        scores=z["scores"]
    rows=json.loads((root/f"words-{step}.json").read_text())
    vocab=json.loads((root/"rank-vocab.json").read_text())
    assert scores.shape==(6000,len(vocab)) and len(rows)==6000 and len(vocab)>1
    assert all(not r["seen_in_train"] for r in rows)
    assert len({r["form"] for r in rows})==6000
    # Base-mode forms may share normalized families; report rather than silently discard.
    assert len({r["form"] for r in rows})==6000
    assert collections.Counter(r["split"] for r in rows)=={"calibration":1000,"holdout":5000}
    return scores,rows,[v["ipa"] for v in vocab]

def lme(s):
    m=s.max()
    return m+np.log(np.exp(s-m).mean())

def entropy(p):
    p=p[p>0]
    return -np.sum(p*np.log(p))

def phonetic(root,step,rows):
    d=json.loads((root/f"alignment-{step}.json").read_text())
    A=np.asarray(d["matrices"]["known2lost"],float)
    B=np.asarray(d["matrices"]["lost2known"],float)
    assert A.shape==(len(d["known_units"]),len(d["lost_units"])) and B.shape==A.T.shape
    assert np.allclose(A,B.T,atol=1e-6)
    k=[i for i,u in enumerate(d["known_units"]) if not u.startswith("<")]
    l=[i for i,u in enumerate(d["lost_units"]) if not u.startswith("<")]
    A=A[np.ix_(k,l)]
    assert (A.sum(1)>0).all() and (A.sum(0)>0).all()
    A/=A.sum(1,keepdims=True)
    known=[d["known_units"][i] for i in k];lost=[d["lost_units"][i] for i in l]
    back=A/A.sum(0,keepdims=True)
    best=A.argmax(1);inverse=back.argmax(0)
    # Weighted by the actual held-out target characters, not by training corpus frequency.
    freq=collections.Counter(c for r in rows for c in r["form"])
    weights=np.array([freq[u] for u in lost],float)
    total=sum(freq.values())
    coverage=weights.sum()/total
    if weights.sum()==0:return {"target_unit_coverage":float(coverage),"target_weighted_mutual_best":None}
    reciprocity=best[inverse]==np.arange(len(lost))
    ent=np.array([entropy(back[:,j])/math.log(len(known)) for j in range(len(lost))])
    return {"target_unit_coverage":float(coverage),"target_weighted_mutual_best":float(np.average(reciprocity,weights=weights)),
        "target_weighted_inverse_entropy":float(np.average(ent,weights=weights)),
        "note":"Bidirectional scores are transposes, not independent evidence. Weighting restricted to matched evaluation orthographic units."}

def score(a,b,p,length):
    va=np.isfinite(a);vb=np.isfinite(b);vp=np.isfinite(p)
    common=va&vb
    assert common.any() and va.any() and vp.any()
    # Stable ties preserve fixed candidate ID order.
    ix=np.flatnonzero(va); ids=ix[np.argsort(-a[ix],kind="stable")];s=a[ids].astype(float)
    ip=np.flatnonzero(vp);prev=ip[np.argsort(-p[ip],kind="stable")][:10]
    probs=np.exp(s-s[0]);probs/=probs.sum()
    x=a[common].astype(float);y=b[common].astype(float)
    return {"valid_candidates":int(va.sum()),"common_support_jaccard":float(common.sum()/(va|vb).sum()),
        "best_per_char":float(s[0]/length),"gain_best_per_char":float((x.max()-y.max())/length),
        "gain_lme_per_char":float((lme(x)-lme(y))/length),
        "margin_per_char":float((s[0]-s[1])/length) if len(s)>1 else None,
        "normalized_entropy":float(entropy(probs)/math.log(len(probs))) if len(probs)>1 else 0.,
        "top1_softmax":float(probs[0]),"top1_id":int(ids[0]),
        "top1_stable_previous":int(ids[0]==prev[0]),
        "top10_jaccard_previous":len(set(ids[:10])&set(prev))/len(set(ids[:10])|set(prev))}

def main():
    p=argparse.ArgumentParser()
    for k in ("current","initial","previous"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--previous-step",type=int,required=True)
    a=p.parse_args()
    X,rows,v=load(a.current,a.step);Y,r0,v0=load(a.initial,0);P,rp,vp=load(a.previous,a.previous_step)
    assert v==v0==vp
    def ids(rs):return [(r["form"],r["split"],r["ipa"],r["family"]) for r in rs]
    assert ids(rows)==ids(r0)==ids(rp)
    detail=[{**r,**score(x,y,z,r["length"])} for r,x,y,z in zip(rows,X,Y,P)]
    out={}
    for split in ("calibration","holdout"):
        ds=[r for r in detail if r["split"]==split]
        stats={"n":len(ds)}
        for k in ("valid_candidates","common_support_jaccard","best_per_char","gain_best_per_char","gain_lme_per_char","margin_per_char","normalized_entropy","top1_softmax","top1_stable_previous","top10_jaccard_previous"):
            vals=[r[k] for r in ds if r[k] is not None]
            stats[k]=float(np.mean(vals)) if vals else None
        counts=collections.Counter(r["top1_id"] for r in ds)
        stats["hub_share"]=max(counts.values())/len(ds)
        stats["effective_top1_candidates"]=float(np.exp(entropy(np.array(list(counts.values()))/len(ds))))
        stats.update(phonetic(a.current,a.step,ds))
        annotated=[r for r in ds if "self_rank" in r]
        stats.update(annotated_n=len(annotated),unannotated_n=len(ds)-len(annotated),unique_families=len({r["family"] for r in ds}),unique_ipa=len({r["ipa"] for r in ds}),vocab_size=len(v))
        stats["gold_coverage"]=sum(r["self_rank"]>0 for r in annotated)/len(annotated) if annotated else None
        for k in (1,5,10):
            hits=sum(0<r["self_rank"]<=k for r in annotated)
            stats[f"gold_hits_top{k}"]=hits
            stats[f"gold_top{k}_annotated"]=hits/len(annotated) if annotated else None
            stats[f"gold_top{k}_all_rows_lower_bound"]=hits/len(ds) if annotated else None
        if len(annotated)==len(ds):
            stats["self_coverage"]=stats["gold_coverage"]
            for k in (1,5,10):stats[f"self_top{k}"]=stats[f"gold_top{k}_annotated"]
        out[split]=stats
    cols=list(dict.fromkeys(k for r in detail for k in r))
    with (a.current/f"word-metrics-{a.step}.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(detail)
    payload={"step":a.step,"metrics":out,"scope":"descriptive, not calibrated linguistic affinity; no training rows"}
    (a.current/f"analysis-{a.step}.json").write_text(json.dumps(payload,sort_keys=True,allow_nan=False)+"\n")
    print("DISJOINT_V2_METRICS",json.dumps(payload,sort_keys=True,allow_nan=False),flush=True)
if __name__=="__main__":main()
