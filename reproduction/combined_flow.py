"""MIT 2019 global candidate-union flow adapted to TACL 2021 posteriors.
Original: j-luo93/NeuroDecipher nd/flow/{min_cost_flow,edit_dist,flow}.py.
Native TACL lexical hypotheses replace free-running character samples.
No gold labels; inaccessible source rows are explicitly excluded from arcs.
"""
import json
import math
import random
import sys
from pathlib import Path
from functools import lru_cache
from ortools.graph.python import min_cost_flow
from rapidfuzz.distance import Levenshtein

@lru_cache(maxsize=2000000)
def edit(a,b):
    return Levenshtein.distance(a,b)/(min(len(a),len(b))+1)

def cost_row(ranks,refs):
    # One hypothesis per distinct lexical form; retain highest score.
    scores={}
    for j,s in ranks:
        j=int(j); s=float(s)
        assert 0<=j<len(refs) and math.isfinite(s)
        scores[j]=max(s,scores.get(j,-math.inf))
    if not scores:
        return None
    top=sorted(scores,key=lambda j:(-scores[j],j))[:20]
    best=max(scores.values())
    weights={j:math.exp(scores[j]-best) for j in top}
    base=sum(weights.values())
    costs=[]
    for j,ref in enumerate(refs):
        # Direct candidate likelihood has zero edit cost. If already sampled,
        # keep its probability only once, as in the original duplicate mask.
        z=base+(math.exp(scores[j]-best) if j in scores and j not in weights else 0.)
        costs.append(sum(p*edit(refs[k],ref) for k,p in weights.items())/z)
    return costs

def solve(data,previous,fraction,seed=20261201):
    refs=data["reference_ids"]
    rows=data["rows"]
    assert len(set(refs))==len(refs) and 0<fraction<=1
    source_words=sorted(rows)
    n,m=len(source_words),len(refs)
    requested=round(n*fraction)
    demand=min(requested,n,m)
    assert demand>0
    costs={w:c for w in source_words if (c:=cost_row(rows[w],refs)) is not None}
    if len(costs)<demand:
        raise RuntimeError(f"Only {len(costs)}/{n} source rows have finite hypotheses; fixed demand {demand} impossible even with complete graph")
    # Same topology as MIT 2019: union of row-wise best candidates,
    # then complete bipartite graph onto this union.
    # Original integer costs are truncated at scale 100 before pruning.
    ints={w:[int(c*100) for c in cs] for w,cs in costs.items()}
    candidates=set()
    for cs in ints.values():
        candidates.update(sorted(range(m),key=lambda j:(cs[j],j))[:min(5,m)])
    union_before=len(candidates)
    if union_before<demand:
        candidates.update(random.Random(seed).sample(sorted(set(range(m))-candidates),demand-union_before))
    targets=sorted(candidates)
    assert len(targets)>=demand
    solver=min_cost_flow.SimpleMinCostFlow()
    source,sink=n+m,n+m+1
    edges={}
    for i,w in enumerate(source_words):
        if w not in ints:
            continue
        solver.add_arc_with_capacity_and_unit_cost(source,i,1,0)
        for j in targets:
            arc=solver.add_arc_with_capacity_and_unit_cost(i,n+j,1,ints[w][j])
            edges[arc]=(w,str(j))
    for j in targets:
        solver.add_arc_with_capacity_and_unit_cost(n+j,sink,1,0)
    solver.set_node_supply(source,demand)
    solver.set_node_supply(sink,-demand)
    status=solver.solve()
    if status!=solver.OPTIMAL:
        raise RuntimeError(f"Global union solver failed: {status}; demand={demand}, eligible={len(costs)}, union={len(targets)}")
    hard={}
    for arc,(w,j) in edges.items():
        if solver.flow(arc):
            hard.setdefault(w,{})[j]=1.
    assert sum(map(len,hard.values()))==demand
    assert len({j for row in hard.values() for j in row})==demand
    # Uniform initial mass = demand/(n*m) per cell, compactly encoded
    # as row mass spread across all m references. Uniform conditioning
    # during the very first training round is the existing neutral bias.
    if not previous:
        previous={w:{"__uniform__":demand/n} for w in source_words}
    decayed={}
    for w in sorted(set(previous)|set(hard)):
        row={j:.9*v for j,v in previous.get(w,{}).items()}
        for j,v in hard.get(w,{}).items():
            row[j]=row.get(j,0)+.1*v
        assert all(math.isfinite(v) and v>=0 for v in row.values())
        assert sum(row.values())<=1.000001
        decayed[w]=row
    real_cost=sum(costs[w][int(j)] for w,row in hard.items() for j in row)
    return decayed,dict(requested_demand=requested,demand=demand,matched=demand,
        eligible_rows=len(costs),source_rows=n,reference_words=m,
        candidate_union_before=union_before,candidate_union_after=len(targets),
        random_added=len(targets)-union_before,capacity=1,seed=seed,
        total_cost=real_cost,mean_cost=real_cost/demand,
        quantized_cost=solver.optimal_cost()/100,hard=hard,decay=.9,
        top_k=5,posterior_k=20,uniform_initialization=True,
        cost="normalized expected edit distance; TACL lexical hypotheses plus direct likelihood",
        topology="global candidate union complete bipartite")

def self_test():
    # All eight rows prefer the same five candidates, so original per-row
    # pruning cannot satisfy demand 8. Global fallback must recover it.
    data={"reference_ids":["a","b","c","d","e","f","g","h"],
          "rows":{str(i):[(0,0.),(0,-1.)] for i in range(8)}}
    f,r=solve(data,{},1.,7)
    assert r["candidate_union_before"]==5 and r["random_added"]==3
    assert r["matched"]==8 and len({j for row in r["hard"].values() for j in row})==8
    assert all(abs(sum(row.values())-1.)<1e-8 for row in f.values())
    assert f==solve(data,{},1.,7)[0]
    assert cost_row([(0,0.),(0,-1.)],["a","ab"])==[0.,.5]
    f2,r2=solve(data,f,.5,7)
    assert r2["matched"]==4 and all(sum(row.values())<=1.000001 for row in f2.values())
    try:
        solve({"reference_ids":["a","b"],"rows":{"0":[],"1":[(0,0.)]}},{},1.)
    except RuntimeError as exc:
        assert "source rows" in str(exc)
    else:
        raise AssertionError("Missing source hypotheses must not be fabricated")
    print("GLOBAL_FLOW_SELF_TEST_PASS",flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        self_test()
    else:
        inp,prev,out,report=map(Path,sys.argv[1:5])
        data=json.loads(inp.read_text())
        previous=json.loads(prev.read_text()) if prev.exists() else {}
        flow,metrics=solve(data,previous,float(sys.argv[5]),int(sys.argv[6]) if len(sys.argv)>6 else 20261201)
        out.write_text(json.dumps(flow,sort_keys=True)+"\n")
        report.write_text(json.dumps(metrics,sort_keys=True,indent=2)+"\n")
        print("FLOW_PASS",metrics["matched"],metrics["mean_cost"],metrics["candidate_union_before"],metrics["candidate_union_after"])
