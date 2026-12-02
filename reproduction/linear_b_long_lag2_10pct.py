"""Independent 3000-update Lag2 experiment; keep the original 50-update trial untouched."""
import argparse
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from frozen_flow.protocol import TRAIN, VOCAB, DEV, DEMAND
from frozen_flow.decide import decide
from linear_b_benchmark import read_json, sha, write_json
from mit2019.run import prepare_model

SEED = 74824
SCHEDULE = dict(rounds=300, epochs_per_round=10, final_demand=37, increment=8,
                warmup_rounds=2, known_batch_size=0, source_chunk_size=8,
                learning_rate=.005, lag_mode="lag2")

def sample(full, blind):
    for name,digest in (("train",TRAIN),("candidate_vocabulary",VOCAB),("dev",DEV)):
        assert sha(full/(name+".json"))==digest, name
    train=read_json(full/"train.json")
    dev=read_json(full/"dev.json")
    assert len(train)==735 and len(set(train))==735 and len(dev)==92
    assert not set(train).intersection(dev)
    # Stable label-free selection; SHA-256 avoids Python-version-dependent RNG sampling.
    chosen=sorted(sorted(train,key=lambda w:(hashlib.sha256((str(SEED)+":"+w).encode("utf-8")).hexdigest(),w))[:74])
    blind.mkdir(parents=True,exist_ok=False)
    write_json(blind/"train.json",chosen)
    for name in ("candidate_vocabulary","dev"):
        shutil.copyfile(full/(name+".json"),blind/(name+".json"))
    write_json(blind/"sample.json",dict(seed=SEED,method="sha256 rank",full_train_sha256=TRAIN,
        full_train_count=735,sample_count=74,sample_sha256=sha(blind/"train.json"),vocab_sha256=VOCAB,dev_sha256=DEV))
    print("BLIND_SAMPLE",read_json(blind/"sample.json"),flush=True)

def check(evidence, blind, target):
    sample_manifest=read_json(blind/"sample.json")
    assert sample_manifest["full_train_sha256"]==TRAIN and sample_manifest["sample_count"]==74
    sample_hash=sample_manifest["sample_sha256"]
    assert len(read_json(blind/"train.json"))==74
    for name, digest in (("train", sample_hash), ("candidate_vocabulary", VOCAB), ("dev", DEV)):
        assert sha(blind / (name + ".json")) == digest, name
    if not target:
        assert not (evidence / "checkpoint.pt").exists()
        return
    cp = evidence / "checkpoint.pt"
    status = read_json(evidence / "status.json")
    assert sha(cp) == status["checkpoint_sha256"]
    state = torch.load(cp, map_location="cpu")
    identity, trainer = state["identity"], state["trainer"]
    assert state["version"] == 1
    assert (identity["seed"], identity["threads"], identity["train_sha256"], identity["vocabulary_sha256"]) == (SEED, 4, sample_hash, VOCAB)
    assert status["schedule"] == trainer["schedule"] == SCHEDULE
    assert trainer["updates"] == status["updates"] == target
    assert 10 * trainer["rounds_done"] + trainer["epochs_done"] == target
    assert (trainer["rounds_done"], trainer["epochs_done"]) == (status["rounds"], status["epochs"])
    assert len(trainer["history"]) == trainer["rounds_done"]
    if target == 3000:
        assert (trainer["rounds_done"], trainer["epochs_done"]) == (300, 0)
    else:
        # Stop before the next E-step and any parameter reset at a round boundary.
        assert 1 <= trainer["epochs_done"] <= 10
    assert np.isfinite(trainer["flow"]).all()
    assert (trainer["flow"] >= 0).all()
    assert all(k in trainer for k in ("model","optimizer","flow","pending_batches","solver_rng","sampler_rng","rng"))
    print("CHECKPOINT_GATE",target,status["rounds"],status["epochs"],status["checkpoint_sha256"],flush=True)

def freeze(evidence, blind, target, out):
    from xib.aligned_corpus.char_set import CharSetFactory
    from xib.aligned_corpus.data_loader import AlignedTextBatch
    from xib.training.evaluator import AlignedExtractEvaluator
    from linear_b_adapter import predict
    check(evidence, blind, target)
    cp=evidence/"checkpoint.pt"; digest=sha(cp)
    state=torch.load(cp,map_location="cpu")
    expected=state["identity"]
    config={k:expected[k] for k in ("seed","band","threads","norm_ratio","edit_penalty")}
    out.mkdir(parents=True,exist_ok=False)
    work=out/"inference"; work.mkdir()
    model,_,_,actual=prepare_model(SimpleNamespace(blind=blind,out=work,**config))
    assert actual==expected, "Runtime/corpus identity differs"
    model.load_state_dict(state["trainer"]["model"],strict=True)
    model.eval()
    AlignedTextBatch.lost_char_set=CharSetFactory().get_char_set([], "lb", False)
    AlignedTextBatch.known_vocab=model.vocab
    manager=SimpleNamespace(model=model,evaluator=AlignedExtractEvaluator(model,None,model.vocab))
    keys=[str(f) for f in model.vocab.vocab]
    identity=dict(reference_ids=keys,source_ids=actual["source_charset"],ipa_groups=dict(zip(keys,actual["greek_aliases"])))
    words=read_json(blind/"dev.json")
    forms=[list(map(str,e.units)) for e in model.vocab.vocab]
    aliases=[identity["ipa_groups"][k] for k in keys]
    rows,full={},dict.fromkeys(words,[])
    native=predict(manager,identity,words,full_ranks=full,score_rows=rows,score_limit=None)
    scores=np.full((len(words),len(forms)),-np.inf,dtype=np.float64)
    for i,word in enumerate(words):
        for j,value in rows.get(word,[]):
            scores[i,j]=value
    axes=dict(words=words,forms=forms,aliases=aliases)
    methods,summary=decide(scores,axes,DEMAND,SEED)
    assert sha(cp)==digest
    assert all(set(methods["lexical"][w])==set(full[w]) for w in words)
    np.save(out/"raw.npy",scores,allow_pickle=False)
    write_json(out/"axes.json",axes)
    write_json(out/"predictions.json",methods)
    write_json(out/"ranks.json",dict(native=native,full=full))
    write_json(out/"freeze.json",dict(step=target,seed=SEED,variant="lag2",checkpoint=digest,dev_sha256=DEV,
          sample=read_json(blind/"sample.json"),summary=summary,files={name:sha(out/name) for name in ("raw.npy","axes.json","predictions.json","ranks.json")}))
    print("BLIND_MILESTONE",target,summary,flush=True)

def score(root, labels, out):
    from frozen_flow.score import evaluate
    assert sha(labels)=="23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4"
    gold=read_json(labels)
    rows=[]
    for p in sorted(root.glob("milestone-*"),key=lambda p:int(p.name.split("-")[-1])):
        m=read_json(p/"freeze.json")
        assert (m["seed"],m["variant"],m["dev_sha256"])==(SEED,"lag2",DEV)
        assert m["step"]==int(p.name.split("-")[-1])
        assert all(sha(p/name)==digest for name,digest in m["files"].items())
        result=evaluate(read_json(p/"predictions.json"),gold,DEMAND)
        result.update(step=m["step"],checkpoint=m["checkpoint"])
        rows.append(result)
        print("DEV_MILESTONE",m["step"],result["full"],result["comparison_on_same_words"],flush=True)
    assert rows
    write_json(out,rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(dest="cmd",required=True)
    for name in ("check","freeze"):
        a=subs.add_parser(name)
        a.add_argument("evidence",type=Path)
        a.add_argument("blind",type=Path)
        a.add_argument("target",type=int)
        if name=="freeze": a.add_argument("out",type=Path)
    a=subs.add_parser("sample")
    a.add_argument("full",type=Path)
    a.add_argument("blind",type=Path)
    a=subs.add_parser("score")
    for name in ("root","labels","out"): a.add_argument(name,type=Path)
    a=p.parse_args()
    if a.cmd=="sample": sample(a.full,a.blind)
    elif a.cmd=="check": check(a.evidence,a.blind,a.target)
    elif a.cmd=="freeze": freeze(a.evidence,a.blind,a.target,a.out)
    else: score(a.root,a.labels,a.out)
