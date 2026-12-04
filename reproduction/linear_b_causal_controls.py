"""Causal pilot: separate source representation, corpus size, seed and oracle controls.
All learned arms use the same FlowExtractModel and whole-word ranking. Oracle arms
are non-neural upper-bound diagnostics, not decipherments. No final test labels.
"""
import argparse, csv, hashlib, json, re, unicodedata
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
from linear_b_adapter import GREEK
from linear_b_benchmark import read_json, write_json, sha
from mit2019.run import build_model
from mit2019.training import FlowTraining, Schedule
from frozen_flow.protocol import TRAIN, VOCAB, DEV
from syllabic_gap_sweep import install
from benchmark_inputs import safe_inputs

def stable(x):
    return hashlib.sha256(("74824:"+x).encode()).hexdigest()

def ipa(w):
    return "".join(GREEK[c] for c in w)

def atoms(s):
    out=[]
    for c in s:
        if out and (unicodedata.combining(c) or c in "ʰʷːˑ"):
            out[-1]+=c
        else:
            out.append(c)
    return out

def units(s, mode):
    a=atoms(s)
    if mode=="alphabet": return tuple(a)
    vowels=set("ɑaeɛæɐəɪiɨɔoʊuɯyøœɒ")
    out=[]; i=0
    while i<len(a):
        if i+1<len(a) and a[i][0] not in vowels and a[i+1][0] in vowels:
            out.append(a[i]+a[i+1]); i+=2
        else:
            out.append(a[i]); i+=1
    return tuple(out)

def synthetic(a, labels, vocab):
    if a.arm.startswith("greek"):
        rows=[(w,ipa(sorted(ys)[0])) for w,ys in labels["train"].items()]
        evalrows=[(w,ipa(sorted(ys)[0]),{sorted(ys)[0]}) for w,ys in labels["dev"].items()]
        candidates=vocab
        alias={x:x for x in candidates}
    else:
        def load(p):
            with p.open(encoding="utf8") as f:
                return [(r["lost_token"].split(";")[1],r["lost_token"].split(";")[2][1:-1])
                        for r in csv.DictReader(f,delimiter="\t")]
        rows=load(a.gothic/"corpus.tsv")
        gold=read_json(a.gothic/"gold.json")
        evalrows=[(w,s,set(gold[w]["gold"])) for w,s in load(a.gothic/"holdout.tsv")]
        raw=sorted(set(re.findall(r":\{([^}]+)\}",(a.gothic/"reference.stems").read_text())))
        assert len(raw)==633,len(raw)
        # Preserve actual PG stem transcriptions, using neutral IDs for vocabulary entries.
        candidates=[chr(0xf000+i) for i in range(len(raw))]
        alias=dict(zip(candidates,raw))
        GREEK.update(alias)
    # Same selection in alphabetic and syllabic arms. Limit on underlying phonemes,
    # not transformed length; deduplicate IPA before selecting the source sample.
    unique={}
    for w,s in sorted(rows,key=lambda x:(stable(x[0]),x[0])):
        if s and len(atoms(s))<=20: unique.setdefault(s,w)
    selected=sorted(unique,key=stable)[:74]
    assert len(selected)==74
    mode="alphabet" if a.arm.endswith("alphabet") else "syllable"
    tokens=sorted({t for s in selected for t in units(s,mode)})
    mapping={t:chr(0xe000+i) for i,t in enumerate(tokens)}
    def encode(s):
        u=units(s,mode)
        if not u or any(t not in mapping for t in u):return None
        return "".join(mapping[t] for t in u)
    train=sorted(set(encode(s) for s in selected))
    assert None not in train and len(train)==74
    ev=[]
    for w,s,g in evalrows:
        x=encode(s)
        reason="unseen_unit" if x is None else "training_overlap" if x in train else None
        if x and len(x)>20:reason="length"
        ev.append((w,x,g,reason))
    write_json(a.out/"synthetic_manifest.json",{"mode":mode,"source_units":len(mapping),
      "source_map":mapping,"underlying_train_sha256":hashlib.sha256("\n".join(selected).encode()).hexdigest(),
      "train":train,"eval_count":len(ev),"representation":"lossless greedy CV grouping; no deletion of consonants"})
    return train,candidates,ev,alias

def real(a,labels,vocab):
    train=read_json(a.blind/"train.json")
    assert len(train)==735 and sha(a.blind/"train.json")==TRAIN
    assert sha(a.blind/"candidate_vocabulary.json")==VOCAB
    assert sha(a.blind/"dev.json")==DEV
    if a.arm!="full":train=sorted(sorted(train,key=lambda w:(stable(w),w))[:74])
    ev=[(w,w,set(ys),None) for w,ys in sorted(labels["dev"].items())]
    return train,vocab,ev,{x:x for x in vocab}

def evaluate(a,model,identity,charset,evalrows,alias,step):
    model.eval()
    ids={x:i for i,x in enumerate(charset)}
    rows=[]; pending=[]
    for w,x,g,reason in evalrows:
        if reason is None and (not x or set(x)-set(ids)):reason="unseen_unit"
        if reason is not None:rows.append({"id":w,"rank":None,"reason":reason,"gold_in_vocab":bool(g&set(alias.values()))})
        else:pending.append((w,x,g))
    with torch.no_grad():
        for i in range(0,len(pending),8):
            batch=pending[i:i+8]
            lens=torch.tensor([len(x) for _,x,_ in batch])
            glyphs=torch.nn.utils.rnn.pad_sequence([torch.tensor([ids[c] for c in x]) for _,x,_ in batch],batch_first=True)
            scores=model.score_words(glyphs,lens,"lag2").log_probs.detach().cpu().numpy()
            for (w,x,g),v in zip(batch,scores):
                ranked=[]
                for j in np.argsort(-v,kind="stable"):
                    if np.isfinite(v[j]):ranked.extend(alias[y] for y in identity["greek_aliases"][int(j)])
                rank=next((j for j,y in enumerate(ranked,1) if y in g),None)
                rows.append({"id":w,"rank":rank,"reason":None,"gold_in_vocab":bool(g&set(alias.values()))})
    result=summary(rows,step)
    write_json(a.out/("eval-%s.json"%step),{"summary":result,"rows":rows})
    print("CAUSAL_EVAL",a.arm,a.seed,json.dumps(result),flush=True)

def summary(rows,step):
    n=len(rows); covered=sum(r["reason"] is None for r in rows)
    eligible=sum(r["gold_in_vocab"] for r in rows)
    hits={str(k):sum(r["rank"] is not None and r["rank"]<=k for r in rows) for k in (1,5,10)}
    return {"step":step,"n":n,"evaluated":covered,"gold_in_vocab":eligible,"hits":hits,
      "accuracy":{k:v/n for k,v in hits.items()},"blocked":dict(Counter(r["reason"] for r in rows if r["reason"]))}

def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]

def reading(c):
    n=unicodedata.name(c,"").split()
    if "SYLLABLE" not in n:return None
    t=n[-1].lower()
    if not re.fullmatch("[a-z]+",t):return None
    return t.replace("a","ɑ").replace("q","kʷ").replace("z","zd")

def fixed_cost(syllables,target):
    # Known CV-to-phoneme mapping, no weights fitted. Permit one syllable to
    # align to up to four phonetic units, and allow insertion/deletion.
    b=atoms(target); n=len(b)
    row=[j*.8 for j in range(n+1)]
    for s in syllables:
        new=[row[0]+.8*len(atoms(s))]
        for j in range(1,n+1):
            options=[new[j-1]+.8,row[j]+.8*len(atoms(s))]
            for k in range(1,min(4,j)+1):
                src=atoms(s); dst=b[j-k:j]
                # Known Linear B R series also represents L.
                cost=min(edit(src,dst),edit([x.replace("r","l") for x in src],dst))
                options.append(row[j-k]+cost)
            new.append(min(options))
        row=new
    return row[-1]/max(1,sum(len(atoms(s)) for s in syllables),n)

def oracle(a,labels,vocab):
    rows=[];phon={y:ipa(y) for y in vocab}
    for w,g in sorted(labels["dev"].items()):
        ss=[reading(c) for c in w]
        if None in ss:
            rows.append({"id":w,"rank":None,"reason":"unsupported_sign","gold_in_vocab":True});continue
        s="".join(ss)
        def cost(y):
            p=phon[y]
            if a.arm=="transliteration":return edit(atoms(s),atoms(p))/max(1,len(atoms(s)),len(atoms(p)))
            return fixed_cost(ss,p)
        ordered=sorted(vocab,key=lambda y:(cost(y),y))
        rank=next((j for j,y in enumerate(ordered,1) if y in g),None)
        rows.append({"id":w,"rank":rank,"reason":None,"gold_in_vocab":True})
    result=summary(rows,0)
    write_json(a.out/"eval-oracle.json",{"summary":result,"rows":rows,"limitation":"Unicode conventional readings, special/unknown signs excluded; no neural fit"})
    print("CAUSAL_ORACLE",a.arm,json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",required=True);p.add_argument("--seed",type=int,default=74824)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--blind",type=Path,required=True)
    p.add_argument("--gothic",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=20);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    labels,vocab=safe_inputs(a.source)
    if a.arm in ("transliteration","fixed-map"):oracle(a,labels,vocab);return
    if a.arm.startswith(("greek","gothic")):train,candidates,ev,alias=synthetic(a,labels,vocab)
    else:train,candidates,ev,alias=real(a,labels,vocab)
    assert len(candidates)==len(set(candidates))
    install(.5)
    args=SimpleNamespace(out=a.out,seed=a.seed,band=20,threads=4,edit_penalty=3.5,norm_ratio=.2)
    model,glyphs,lengths,identity,charset=build_model(args,train,candidates)
    demand=len(train)//2; increment=max(1,round(len(train)/10))
    schedule=Schedule(300,10,demand,increment,2,0,8,.005,"lag2")
    trainer=FlowTraining(model,glyphs,lengths,identity["ipa_forms"],schedule,a.seed)
    manifest={"arm":a.arm,"seed":a.seed,"train_count":len(train),"candidate_count":len(candidates),
      "native_candidate_count":len(identity["ipa_forms"]),"source_units":len(charset)-1,
      "steps":a.steps,"objective":"MIT2019 FlowExtractModel, lag2, gap=.5",
      "evaluation":"forced whole-word lexical ranking, dev only; not native span extraction",
      "train_sha256":hashlib.sha256("\n".join(train).encode()).hexdigest()}
    write_json(a.out/"manifest.json",manifest)
    print("CAUSAL_PREFLIGHT",json.dumps(manifest),flush=True)
    def persist():
        tmp=a.out/"checkpoint.tmp"
        torch.save({"manifest":manifest,"identity":identity,"charset":charset,"trainer":trainer.state_dict()},tmp)
        tmp.replace(a.out/"checkpoint.pt")
        write_json(a.out/"status.json",{"updates":trainer.updates,"rounds":trainer.rounds_done,"epochs":trainer.epochs_done})
    evaluate(a,model,identity,charset,ev,alias,0)
    for step in sorted(set([min(5,a.steps),min(10,a.steps),a.steps])):
        trainer.run(persist,step);persist()
        # Evaluation uses no RNG-consuming dropout, restore RNG explicitly.
        state=torch.get_rng_state()
        try:evaluate(a,model,identity,charset,ev,alias,step)
        finally:torch.set_rng_state(state)
    print("CAUSAL_COMPLETE",a.arm,a.seed,flush=True)
if __name__=="__main__":main()
