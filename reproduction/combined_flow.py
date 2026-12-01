"""OR-Tools global one-to-one assignment on truncated native word posterior.
Cost approximates E[edit distance] over top 20 native candidate hypotheses;
it is not sampling from the 2019 free-running seq2seq generator.
"""
import json
import math
import sys
from pathlib import Path
from ortools.graph.python import min_cost_flow

def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]

def solve(data,previous,fraction):
    refs=data["reference_ids"]
    rows=data["rows"]
    source_words=sorted(rows)
    n,m=len(source_words),len(refs)
    source,sink=n+m,n+m+1
    solver=min_cost_flow.SimpleMinCostFlow()
    edges={}
    for i,w in enumerate(source_words):
        solver.add_arc_with_capacity_and_unit_cost(source,i,1,0)
        ranks=rows[w]
        if not ranks:
            continue
        best=max(s for _,s in ranks)
        weights=[math.exp(s-best) for _,s in ranks]
        z=sum(weights)
        costs=[]
        for j,_ in ranks:
            dist=sum(p*edit(refs[k],refs[j]) for (k,_),p in zip(ranks,weights))/z
            costs.append((dist,j))
        for dist,j in sorted(costs)[:5]:
            arc=solver.add_arc_with_capacity_and_unit_cost(i,n+j,1,round(dist*10000))
            edges[arc]=(w,str(j))
    for j in range(m):
        solver.add_arc_with_capacity_and_unit_cost(n+j,sink,1,0)
    demand=round(n*fraction)
    solver.set_node_supply(source,demand)
    solver.set_node_supply(sink,-demand)
    status=solver.solve()
    if status!=solver.OPTIMAL:
        raise RuntimeError(f"Fixed demand {demand} infeasible, status {status}")
    hard={}
    for arc,(w,j) in edges.items():
        if solver.flow(arc):
            hard.setdefault(w,{})[j]=1.
    assert sum(map(len,hard.values()))==demand
    assert len({j for r in hard.values() for j in r})==demand
    decayed={}
    for w in set(previous)|set(hard):
        row={j:.9*v for j,v in previous.get(w,{}).items()}
        for j,v in hard.get(w,{}).items():
            row[j]=row.get(j,0)+.1*v
        decayed[w]=row
    return decayed,dict(demand=demand,matched=demand,total_cost=solver.optimal_cost()/10000,mean_cost=solver.optimal_cost()/10000/demand,hard=hard,decay=.9,top_k=5,posterior_k=20)

if __name__=="__main__":
    inp,prev,out,report=map(Path,sys.argv[1:5])
    data=json.loads(inp.read_text())
    previous=json.loads(prev.read_text()) if prev.exists() else {}
    flow,metrics=solve(data,previous,float(sys.argv[5]))
    out.write_text(json.dumps(flow,sort_keys=True)+"\n")
    report.write_text(json.dumps(metrics,sort_keys=True,indent=2)+"\n")
    print("FLOW_PASS",metrics["matched"],metrics["mean_cost"])
