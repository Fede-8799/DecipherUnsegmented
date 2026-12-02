"""Exploratory, label-free Lag2 cost ablation. A/B/C/D differ only in flow cost."""
import argparse
from pathlib import Path
import sys
import unicodedata
from functools import lru_cache

import numpy as np

ARMS = ("A", "B", "C", "D")
RULES = {
    "A": "Original normalized expected unit-cost Levenshtein",
    "B": "Negative normalized lexical log probability in all flow rounds",
    "C": "Expected edit; substitution 0.5 within broad IPA manner classes, otherwise 1",
    "D": "Expected edit; unit substitutions; gap 0.5 for a final/cluster consonant or a vowel between consonants, otherwise 1",
}
# Broad, language-independent IPA classes, not a Linear B sign dictionary.
GROUPS = (
    "aeiouyæɑɐɒɛɜɞəɘɤɨɪʊʌɔøœɶɯɵʏ",
    "pbtdʈɖcɟkɡgqɢʔ",
    "mnɱɳɲŋɴ",
    "ɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɬɮ",
    "rlɾɹɻɽʀʎʟɭ",
    "jwɥʋɰ",
)
def segment_base(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s))
                   if not unicodedata.combining(c) and c not in "ːˑʰʷʲˠˤ")
def cls(s):
    s = segment_base(s)
    for i, group in enumerate(GROUPS):
        if len(s) == 1 and s in group:
            return i
    return -1

def gaps(form, arm):
    kinds = [cls(t) for t in form]
    weights = np.ones(len(form), dtype=np.float64)
    if arm == "D":
        for i,k in enumerate(kinds):
            before = kinds[i-1] if i else -1
            after = kinds[i+1] if i+1 < len(kinds) else -1
            if ((k>0 and (i==len(kinds)-1 or before>0 or after>0))
                    or (k==0 and before>0 and after>0)):
                weights[i]=0.5
    return weights

def weighted_matrix(forms, arm):
    assert arm in ("C","D")
    forms = tuple(tuple(f) for f in forms)
    if not forms or any(not f for f in forms):
        raise ValueError("Expected nonempty IPA forms")
    tokens = sorted(set(t for f in forms for t in f))
    ids = {t:i for i,t in enumerate(tokens)}
    classified=sum(cls(t)>=0 for t in tokens)
    print("IPA_COST_CLASSES",arm,"classified",classified,"total",len(tokens),"unknown",[t for t in tokens if cls(t)<0],flush=True)
    if classified == 0:
        raise ValueError("No recognized IPA classes; refusing a vacuous weighted distance")
    substitution = np.ones((len(tokens),len(tokens)),dtype=np.float64)
    np.fill_diagonal(substitution,0.0)
    if arm=="C":
        for i,a in enumerate(tokens):
            for j,b in enumerate(tokens):
                if i!=j and cls(a)>=0 and cls(a)==cls(b):
                    substitution[i,j]=0.5
    groups = {}
    for i,f in enumerate(forms):
        groups.setdefault(len(f),[]).append(i)
    result=np.empty((len(forms),len(forms)),dtype=np.float64)
    def pack(ix):
        return (np.array([[ids[t] for t in forms[i]] for i in ix]),
                np.array([gaps(forms[i],arm) for i in ix]))
    # Batch independent word pairs; DP has the same recurrence for every pair.
    for la,ia in groups.items():
        for lb,ib in groups.items():
            for start_a in range(0,len(ia),128):
                ai=ia[start_a:start_a+128]
                a,ga=pack(ai)
                for start_b in range(0,len(ib),128):
                    bi=ib[start_b:start_b+128]
                    b,gb=pack(bi)
                    prev=[np.zeros((len(ai),len(bi)))]
                    for j in range(lb):
                        prev.append(prev[-1]+gb[None,:,j])
                    for i in range(la):
                        cur=[prev[0]+ga[:,None,i]]
                        for j in range(lb):
                            sub=substitution[a[:,i,None],b[None,:,j]]
                            cur.append(np.minimum(np.minimum(prev[j+1]+ga[:,None,i],
                                                             cur[j]+gb[None,:,j]),
                                                  prev[j]+sub))
                        prev=cur
                    result[np.ix_(ai,bi)]=prev[-1]/(1+min(la,lb))
    assert np.array_equal(result,result.T)
    assert np.all(np.diag(result)==0) and np.isfinite(result).all() and (result>=0).all()
    return result

def selftest():
    from mit2019.flow import distance_matrix
    forms=[tuple(s) for s in ("a","e","p","b","s","pr","pir","pirs","piris")]
    c=weighted_matrix(forms,"C")
    d=weighted_matrix(forms,"D")
    baseline=distance_matrix(forms)
    assert c[0,1]==0.25 and c[2,3]==0.25 and c[0,2]==0.5
    assert d[0,1]==baseline[0,1]
    assert d[5,6]==0.5/3 and d[6,7]==0.5/4
    assert np.all(c<=baseline) and np.all(d<=baseline)
    print("WEIGHTED_DISTANCE_SELFTEST_PASS",flush=True)

def install(arm):
    import mit2019.training as training
    import frozen_flow.decide as decision
    from mit2019.flow import flow_round, lexical_costs
    if arm=="B":
        def lexical_schedule(*args):
            demand,_=flow_round(*args)
            return demand,False
        training.flow_round=lexical_schedule
        decision.lexical_costs=lambda log_probs,distances:lexical_costs(log_probs,None)
        # No need to compute an unused edit matrix during fixed-weight scoring.
        decision.distance_matrix=lambda forms:None
    elif arm in ("C","D"):
        def matrix(forms): return weighted_matrix(forms,arm)
        training.distance_matrix=matrix
        decision.distance_matrix=matrix
    print("COST_ARM",arm,RULES[arm],flush=True)

def freeze(arm,evidence,blind,target,out):
    from linear_b_long_lag2_10pct import freeze as base_freeze
    from linear_b_benchmark import read_json, write_json, sha
    import torch
    state=torch.load(evidence/"checkpoint.pt",map_location="cpu")["trainer"]
    assert state["updates"]==target and state["rounds_done"]==4
    assert [h["use_edit"] for h in state["history"]]==([False]*4 if arm=="B" else [False,True,True,True])
    base_freeze(evidence,blind,target,out)
    path=out/"freeze.json"
    manifest=read_json(path)
    manifest.update(cost_arm=arm,cost_rule=RULES[arm],ablation_code_sha256=sha(Path(__file__)))
    write_json(path,manifest)

def score(root,labels,out):
    from linear_b_benchmark import read_json, write_json, sha
    from frozen_flow.protocol import DEMAND, DEV
    from frozen_flow.score import evaluate
    from linear_b_long_lag2_10pct import SEED
    manifests={}
    for arm in ARMS:
        path=root/("distance-"+arm)
        m=read_json(path/"freeze.json")
        assert (m["cost_arm"],m["cost_rule"],m["seed"],m["variant"],m["step"],m["dev_sha256"])==(arm,RULES[arm],SEED,"lag2",50,DEV)
        assert m["ablation_code_sha256"]==sha(Path(__file__))
        assert all(sha(path/name)==digest for name,digest in m["files"].items())
        manifests[arm]=m
    assert len({m["sample"]["sample_sha256"] for m in manifests.values()})==1
    assert sha(labels)=="23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4"
    gold=read_json(labels)
    results={}
    for arm,m in manifests.items():
        methods=read_json(root/("distance-"+arm)/"predictions.json")
        r=evaluate(methods,gold,DEMAND)
        r.update(cost_rule=RULES[arm],checkpoint=m["checkpoint"],sample=m["sample"],seed=SEED)
        results[arm]=r
        print("DEV_DISTANCE_ABLATION",arm,r["full"],r["comparison_on_same_words"],flush=True)
    write_json(out,results)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("train","freeze","score","selftest"))
    p.add_argument("--arm",choices=ARMS)
    a,rest=p.parse_known_args()
    if a.command=="selftest":
        selftest()
    elif a.command=="score":
        assert len(rest)==3
        score(*map(Path,rest))
    elif a.command=="train":
        assert a.arm
        install(a.arm)
        from mit2019.run import main
        sys.argv=[sys.argv[0],*rest]
        main()
    else:
        assert a.arm and len(rest)==4
        install(a.arm)
        freeze(a.arm,Path(rest[0]),Path(rest[1]),int(rest[2]),Path(rest[3]))
