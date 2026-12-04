"""Segmented Esperanto experiment. Same neural objective as pilot; no lexical labels in training."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path
from unittest.mock import patch

import torch
import shutil
import numpy as np
from run_gothic_full_native import rng_state, restore_rng
from dev_misc.arglib import g, parse_args, set_argument
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager
from xib.aligned_corpus.ipa_sequence import IpaSequence
from xib.aligned_corpus.char_set import CharSetFactory
from xib.aligned_corpus.corpus import AlignedCorpus
from xib.aligned_corpus.dataset import AlignedDataset
from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
from run_gothic_full_native import ResumableSampler
from run_conlang_audit_c import COLS
from prepare_conlang_preflight import key


N=633
SEED=83017
SCHEDULE=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper","context_weight","er","ins_del_cost")
COUNTERS=("round","total_step","check","eval","save")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(a):
    corpus=a.preflight/"gothic-pgm.tsv";vocab=a.preflight/"pgm.stems"
    assert digest(corpus)=="8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
    assert digest(vocab)=="cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"
    with corpus.open(encoding="utf-8") as f: source=list(csv.DictReader(f,delimiter="\t"))
    assert len(source)==47729
    forms={};parents={};groups_by_key={}
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y:parents[max(x,y)]=min(x,y)
    for r in source:
        lang,w,ph=r["lost_token"].split(";")
        assert lang=="got" and ph.startswith("{") and ph.endswith("}")
        if not g.min_word_length<=len(w)<=g.max_word_length:continue
        ipa=ph[1:-1]
        if w not in forms:
            forms[w]={"token":r["lost_token"],"ipa":ipa,"gold":set(),"count":0}
            parents[w]=w
        assert forms[w]["ipa"]==ipa
        forms[w]["count"]+=1
        forms[w]["gold"].update(re.findall(r":\{([^}]+)\}",r["known_stems"]))
        keys=[("ipa",ipa)]
        if r["lost_lemma"]:keys.append(("lemma",r["lost_lemma"].split(";")[1]))
        for k in keys:
            if k in groups_by_key:union(w,groups_by_key[k])
            else:groups_by_key[k]=w
    groups=collections.defaultdict(list)
    for w in forms:groups[find(w)].append(w)
    # Hash ordering fixed before model fitting; stratify by availability of attested cognate labels.
    # One evaluation form per connected component; no component overlaps training.
    buckets={False:[],True:[]}
    for k,ws in groups.items():buckets[any(forms[w]["gold"] for w in ws)].append(k)
    chosen={"calibration":[],"holdout":[]};excluded=set()
    for covered,ks in buckets.items():
        ks=sorted(ks,key=lambda k:(key("got-v2-group:"+k),k))
        nt=min(2500,len(ks)//5);nc=min(500,len(ks)//20)
        for split,subset in (("holdout",ks[:nt]),("calibration",ks[nt:nt+nc])):
            for k in subset:
                pool=[w for w in groups[k] if forms[w]["gold"]] if covered else groups[k]
                w=min(pool,key=lambda x:(key("got-v2-form:"+x),x))
                chosen[split].append(w);excluded.add(k)
    train=sorted((w for w in forms if find(w) not in excluded),key=lambda w:(key("got-v2-train:"+w),w))
    for split in chosen:chosen[split].sort(key=lambda w:(key("got-v2-eval:"+w),w))
    assert len(train)>=1000 and len(chosen["holdout"])>=200 and len(chosen["calibration"])>=40
    assert set("".join(chosen["holdout"]+chosen["calibration"]))<=set("".join(train))
    partitions=[train,chosen["calibration"],chosen["holdout"]]
    for i,ws in enumerate(partitions):
        for other in partitions[i+1:]:
            assert not {find(w) for w in ws}&{find(w) for w in other}
            assert not {forms[w]["ipa"] for w in ws}&{forms[w]["ipa"] for w in other}
            assert not set(ws)&set(other)
    meta={}
    for name,ws in zip(("corpus.tsv","calibration.tsv","holdout.tsv"),partitions):
        with (a.out/name).open("w",encoding="utf8",newline="") as f:
            writer=csv.writer(f,delimiter="\t",lineterminator="\n");writer.writerow(COLS)
            for i,w in enumerate(ws):
                writer.writerow((i,0,forms[w]["token"],"","","","",""))
                if name!="corpus.tsv":meta[w]={"ipa":forms[w]["ipa"],"family":find(w),"gold":sorted(forms[w]["gold"])}
    (a.out/"gold.json").write_text(json.dumps(meta,ensure_ascii=False,sort_keys=True))
    shutil.copyfile(vocab,a.out/"reference.stems")
    manifest={"protocol":"gothic-segmented-validity-v1","reference":"pgm","vocab_size":N,"seed":SEED,
        "split":{"training_types":len(train),"calibration_types":len(chosen["calibration"]),"holdout_types":len(chosen["holdout"]),
        "training_overlap":0,"lemma_groups":len(groups),"holdout_annotated":sum(bool(meta[w]["gold"]) for w in chosen["holdout"]),
        "calibration_annotated":sum(bool(meta[w]["gold"]) for w in chosen["calibration"])},
        "files":{n:digest(a.out/n) for n in ("corpus.tsv","calibration.tsv","holdout.tsv","reference.stems","gold.json")},
        "reference_scope":"fixed original 633 PG stems; historically derived from annotated biblical corpus, not an independent lexicon",
        "evaluation_scope":"whole-word ranking of attested PG stems, not prefix-boundary Audit C; no gold labels used for fitting",
        "split_limit":"known lemmas and identical IPA connected components; unknown or ambiguous lemmas can still share roots",
        "training_objective":"native FinalPgm, segmented oracle_word, alpha=0"}
    (a.out/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2))
    print("GOTHIC_SEGMENTED_PREFLIGHT",json.dumps(manifest,sort_keys=True),flush=True)
def setup(a):
    model_lang="pgm"
    root=a.out if a.mode=="prepare" else a.prepared
    corpus=root/"corpus.tsv";vocab=root/"reference.stems"
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),
        "--log_dir",str(a.out/"model"),"--lost_lang","got","--known_lang",model_lang,
        "--char_per_batch","400","--accum_gradients","1","--eval_interval","100","--check_interval","100",
        "--no_save_alignment","--bij_reg_hyper","100","--random_seed","83017","--segmented","--span_candidates","oracle_word"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors();register_tensor_cls(LogTensor);parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);set_random_seeds(SEED)
    assert g.segmented and g.span_candidates=="oracle_word" and g.num_steps==3000
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    return model_lang

def train(a,model_lang):
    manifest=json.loads((a.prepared/"manifest.json").read_text())
    assert manifest["reference"]=="pgm" and manifest["vocab_size"]==N
    CAL_N=manifest["split"]["calibration_types"];TEST_N=manifest["split"]["holdout_types"]
    for n,h in manifest["files"].items(): assert digest(a.prepared/n)==h,n
    gold=json.loads((a.prepared/"gold.json").read_text())
    CharSetFactory().get_char_set(["a"],model_lang,False)
    manager=ExtractManager();trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==N
    assert len(loader.dataset)==manifest["split"]["training_types"]
    datasets=[(split,AlignedDataset(AlignedCorpus.from_tsv("got",model_lang,a.prepared/name)),n)
        for split,name,n in (("calibration","calibration.tsv",CAL_N),("holdout","holdout.tsv",TEST_N))]
    assert all(len(ds)==n for _,ds,n in datasets)
    vocab_ipa=[str(v) for v in manager.evaluator.vocab]
    assert len(vocab_ipa)==N and len(set(vocab_ipa))==N
    (a.out/"rank-vocab.json").write_text(json.dumps([{"ipa":v} for v in vocab_ipa],ensure_ascii=False))
    def fingerprint():
        state,pending=rng_state(),sampler.pending
        try: batches=[sampler.next_indices() for _ in range(12)]
        finally: restore_rng(state);sampler.pending=pending
        return hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    def observe(step):
        # Frozen evaluation, with no training examples in the scoring data and RNG restored.
        saved=rng_state();was_training=manager.model.training
        manager.model.eval()
        matrix=np.full((CAL_N+TEST_N,N),np.nan,dtype=np.float32)
        rows=[];n=0;self_gold=collections.Counter()
        try:
            with torch.no_grad():
                for split,ds,size in datasets:
                    for pos in range(0,size,8):
                        batch=collate_aligned_dataset_items([ds[i] for i in range(pos,min(pos+8,size))]).cuda()
                        ret=manager.model(batch)
                        raw=ret.extracted.matches.raw_ll.rename(None).cpu()
                        if n==0:
                            alignment=ret.costs.alignment
                            maps={d:getattr(alignment,d).rename(None).cpu().tolist() for d in ("known2lost","lost2known") if getattr(alignment,d,None) is not None}
                            (a.out/f"alignment-{step}.json").write_text(json.dumps({"matrices":maps,"lost_units":[str(x) for x in loader.dataset.corpus.char_sets["got"].id2unit],"known_units":[str(x) for x in manager.model.vocab.char_set.id2unit]},ensure_ascii=False))
                        for i,sentence in enumerate(batch.sentences):
                            assert len(sentence.words)==1
                            form=sentence.words[0].lost_token.form
                            j=len(form)-g.min_word_length
                            score=raw[i,0,j,:]
                            valid=torch.isfinite(score)&(score>-9999)
                            assert valid.any(),(split,form,step)
                            matrix[n]=score.masked_fill(~valid,float("nan")).numpy()
                            row={"split":split,"form":form,"length":len(form),"family":gold[form]["family"],"ipa":gold[form]["ipa"],"seen_in_train":False}
                            if True:
                                labels=set(gold[form]["gold"])
                                correct=[k for k,v in enumerate(vocab_ipa) if v in labels and bool(valid[k])]
                                order=torch.argsort(score.masked_fill(~valid,float("-inf")),descending=True,stable=True).tolist()
                                rank=min((order.index(k)+1 for k in correct),default=0)
                                row["gold_rank"]=rank
                                row["gold_annotated"]=bool(labels)
                                row["gold_in_vocab"]=bool(labels.intersection(vocab_ipa))
                                self_gold[split+"_total"]+=1;self_gold[split+"_covered"]+=bool(rank)
                                self_gold[split+"_annotated"]+=bool(labels)
                                for k in (1,5,10):self_gold[f"{split}_top{k}"]+=int(0<rank<=k)
                            rows.append(row);n+=1
            assert n==CAL_N+TEST_N
            assert len({r["form"] for r in rows})==n
            np.savez_compressed(a.out/f"scores-{step}.npz",scores=matrix)
            (a.out/f"words-{step}.json").write_text(json.dumps(rows,ensure_ascii=False))
            (a.out/f"self-metrics-{step}.json").write_text(json.dumps(self_gold,sort_keys=True))
            print("DISJOINT_V2_EVAL",step,n,json.dumps(self_gold,sort_keys=True),flush=True)
        finally:
            restore_rng(saved);manager.model.train(was_training)
    def do_train(dl_reg):
        if a.start:
            state=torch.load(a.resume,map_location="cpu")
            assert state["protocol"]=="gothic-segmented-validity-v1" and state["manifest"]==manifest and state["step"]==a.start
            trainer.model.load_state_dict(state["model"],strict=True);trainer.optimizer.load_state_dict(state["optimizer"])
            for k,v in state["schedule"].items():setattr(trainer,k,v)
            for k,v in state["counters"].items():trainer.tracker[k]._pbar.count=v
            sampler.pending=state["pending"];sampler.batch_digest=state["batch_digest"]
            restore_rng(state["rng"]);set_argument("bij_reg_hyper",state["bij_weight"],_force=True)
            assert trainer.global_step==a.start and fingerprint()==state["next_batches"]
            print("DISJOINT_V2_RESUME_GATE_PASS",a.start,flush=True)
        else:
            torch.empty((),dtype=torch.int64).random_()
            observe(0)
        stats=[]
        while trainer.global_step<a.stop:
            if trainer.global_step==2000:set_argument("bij_reg_hyper",10.0,_force=True)
            task=trainer.tracker.draw_task();assert dl_reg[task] is loader
            m=trainer.train_one_step(loader);trainer.update(trainer.main_tname)
            step=trainer.global_step
            row={"step":step,"bij_weight":float(g.bij_reg_hyper)}
            for name in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg"):
                row[name]=float(getattr(m,name).mean);assert math.isfinite(row[name])
            stats.append(row)
            if step==1 or step%10==0:print("DISJOINT_V2_PROGRESS",json.dumps(row),flush=True)
        assert trainer.global_step==a.stop
        state={"protocol":"gothic-segmented-validity-v1","manifest":manifest,"step":a.stop,"model":trainer.model.state_dict(),
            "optimizer":trainer.optimizer.state_dict(),"schedule":{k:getattr(trainer,k) for k in SCHEDULE},
            "counters":{k:trainer.tracker[k].value for k in COUNTERS},"rng":rng_state(),"pending":sampler.pending,
            "batch_digest":sampler.batch_digest,"next_batches":fingerprint(),"bij_weight":float(g.bij_reg_hyper)}
        torch.save(state,a.out/"checkpoint.pt")
        (a.out/"training-diagnostics.json").write_text(json.dumps(stats))
        observe(a.stop)
        print("DISJOINT_V2_STAGE_COMPLETE",a.stop,flush=True)
        raise SystemExit(0)
    with patch.object(trainer,"train",do_train),patch.object(loader,"get_next_batch",sampler.next_batch):manager.run()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["prepare","train"],required=True)
    p.add_argument("--preflight",type=Path);p.add_argument("--prepared",type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--reference",default="pgm",choices=["pgm"])
    p.add_argument("--start",type=int,default=0);p.add_argument("--stop",type=int,default=500);p.add_argument("--resume",type=Path)
    a=p.parse_args()
    for k in ("preflight","prepared","out","resume"):
        if getattr(a,k):setattr(a,k,getattr(a,k).resolve())
    a.out.mkdir(parents=True,exist_ok=False)
    model_lang=setup(a)
    if a.mode=="prepare":prepare(a)
    else:
        assert bool(a.resume)==bool(a.start) and 0<=a.start<a.stop<=3000 and a.stop-a.start==500
        train(a,model_lang)
