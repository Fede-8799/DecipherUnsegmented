"""Frozen ±2 vs unbanded Gothic likelihood/decoder audit, same authenticated weights."""
import argparse, hashlib, json, math, time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

K=(1,5,10)
N=7066
EXPECTED={"prefix":[2317,2863,2896], "exact":[2098,2531,2559]}

def fixtures():
    # Finite consuming paths for the live one2two recurrence: 1→0/1/2.
    from itertools import product
    def exhaustive(n,m,band):
        return any(sum(v)==m and all(not j or band is None or abs(i-j)<=band
                   for i,j in ((i,sum(v[:i])) for i in range(1,n+1)))
                   for v in product(range(3),repeat=n))
    def lattice(n,m,band):
        fs={(0,0)}
        for i in range(1,n+1):
            for j in range(m+1):
                if j and band is not None and abs(i-j)>band:
                    continue
                if any((i-1,j-k) in fs for k in range(3)):
                    fs.add((i,j))
        return (n,m) in fs
    for n,m,band in product(range(1,6),range(10),(2,None)):
        assert lattice(n,m,band)==exhaustive(n,m,band)
    assert lattice(4,7,None) and not lattice(4,7,2)
    assert {j for j in range(3) if lattice(2,j,2)}=={j for j in range(3) if lattice(2,j,None)}
    print("BAND_SYNTHETIC_GATE_PASS",flush=True)

def audit(args):
    import torch
    from gothic_skeireins_predict import begin, unchanged, g
    from gothic_frozen_global_diagnostics import top_pairs
    if args.mode=="wide":
        assert "GOTHIC_FULL_GRID_ABLATION" in Path(args.model_source).read_text()
    manager,state=begin(args,args.corpus)
    assert g.one2two and g.inference_mode=="old" and g.span_candidates=="all"
    ev=manager.evaluator
    assert len(ev.dl.dataset)==3879
    ranking=[]; vocab=ev.vocab; vmap={s:i for i,s in enumerate(vocab)}
    lends=torch.tensor([len(v) for v in vocab],dtype=torch.float32)
    orig=ev._get_annotations_for_batch; tic=time.monotonic()
    def observe(ret,batch):
        records=orig(ret,batch)
        raw=ret.extracted.matches.raw_ll.rename(None).cpu()
        viable=ret.extracted.viable_spans.viable.rename(None).cpu()
        for j,record in enumerate(records):
            matrix=raw[j]; minimum=g.min_word_length
            pool={}
            for pred in record.pred.segments:
                p,=pred.single_segments
                s,e=int(p.start),int(p.end)
                assert s not in pool and bool(viable[j,s,e-s+1-minimum])
                cand,_=top_pairs(matrix,lends,minimum,s,[e-s+1-minimum],False)
                assert len(cand)==10
                pool[s]=(e,[int(q[2]) for q in cand])
            slots=sorted(pool.items())
            assert all(a[1][0]<b[0] for a,b in zip(slots,slots[1:]))
            gold=[]
            for entry in record.gold.segments:
                spans=[(int(s.start),int(s.end)) for s in entry.single_segments]
                ids=sorted({vmap[x] for x in entry.aligned_contents if x in vmap})
                reach=False; fixed=0
                for s,e in spans:
                    col=e-s+1-minimum
                    if not (0<=s<matrix.shape[0] and 0<=col<matrix.shape[1] and bool(viable[j,s,col])):
                        continue
                    scores=matrix[s,col]
                    reach |= any(bool(torch.isfinite(scores[v]) & (scores[v]>-9999.0)) for v in ids)
                    candidates,_=top_pairs(matrix,lends,minimum,s,[col],False)
                    p=next((z for z,q in enumerate(candidates,1) if q[2] in ids),0)
                    if p and (not fixed or p<fixed):
                        fixed=p
                gold.append([spans,ids,reach,fixed])
            ranking.append([hashlib.sha256(str(record.gold.content).encode()).hexdigest(),slots,gold])
        return records
    with torch.no_grad(),patch.object(ev,"_get_annotations_for_batch",observe):
        ev.evaluate("0_2600")
    unchanged(manager,state)
    assert len(ranking)==3879 and sum(len(z[2]) for z in ranking)==N
    args.out.mkdir(exist_ok=True)
    (args.out/(args.mode+".json")).write_text(json.dumps({"rows":ranking,"seconds":time.monotonic()-tic},allow_nan=False))
    print("BAND_ARM_READY", args.mode,flush=True)

def hits(slots,spans,ids,k,mode):
    return any(start==s and (end==e if mode=="exact" else end<=e) and any(v in ids for v in stemlist[:k])
               for start,(end,stemlist) in slots for s,e in spans)

def summarize(out):
    data=[json.loads((out/(arm+".json")).read_text()) for arm in ("native","wide")]
    assert len(data[0]["rows"])==len(data[1]["rows"])==3879
    totals={}; transitions={}; budgets=Counter(); diag=Counter()
    for (h,a,ga),(z,b,gb) in zip(*(x["rows"] for x in data)):
        assert h==z and len(ga)==len(gb)
        n=min(len(a),len(b))
        budgets.update(native_natural=len(a),wide_natural=len(b),matched_each=n)
        for (sp,ids,ar,aq),(osp,oids,br,bq) in zip(ga,gb):
            assert sp==osp and ids==oids
            diag.update(native_reachable=int(ar),wide_reachable=int(br),
                        newly_reachable=int(br and not ar), newly_unreachable=int(ar and not br),
                        native_gold_bounds_top10=int(0<aq<=10),wide_gold_bounds_top10=int(0<bq<=10))
            for comparison,aa,bb in (("natural",a,b),("same_budget",a[:n],b[:n])):
                for rule in ("exact","prefix"):
                    tag=comparison+"/"+rule
                    if tag not in totals:
                        totals[tag]={"native":[0,0,0],"wide":[0,0,0]}
                        transitions[tag]=[Counter() for _ in K]
                    for i,k in enumerate(K):
                        l=hits(aa,sp,ids,k,rule);r=hits(bb,sp,ids,k,rule)
                        totals[tag]["native"][i]+=l; totals[tag]["wide"][i]+=r
                        transitions[tag][i][str(int(l))+"->"+str(int(r))]+=1
    for rule,expected in EXPECTED.items():
        assert totals["natural/"+rule]["native"]==expected, totals
    for v in transitions.values():
        assert all(sum(x.values())==N for x in v)
    assert diag["newly_unreachable"]==0
    result=dict(gate_pass=True,denominator=N,top_k=K,scope="training corpus; frozen",comparisons=totals,
                transitions=transitions,gold_span_diagnostic=dict(diag),
                emitted_pairs={key:[value*k for k in K] for key,value in budgets.items()},
                matched_policy="Both arms retain earliest min(native starts,wide starts) decoded slots per sentence; no gold used. Natural counts above measured separately.",
                eval_seconds={arm:x["seconds"] for arm,x in zip(("native","wide"),data)})
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("GOTHIC_ALIGNMENT_BAND_SUMMARY",json.dumps(result,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("selftest","native","wide","summary"))
    for n in ("tmp","corpus","vocab","weights","status","out","model_source"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.mode=="selftest":
        fixtures()
    elif a.mode=="summary":
        summarize(a.out)
    else:
        audit(a)
