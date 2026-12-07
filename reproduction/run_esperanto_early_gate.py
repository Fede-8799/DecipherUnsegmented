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
from run_conlang_audit_c import target_ipa, COLS
from prepare_conlang_preflight import sentences, tokens, key

VOICES = {"epo":"eo","fra":"fr","ita":"it","lat":"la","deu":"de","rus":"ru","tur":"tr","fin":"fi","spa":"es","por":"pt","ron":"ro","cat":"ca"}
ROMANCE = ["fra","ita","spa","por","ron","cat"]
N=int(os.environ["EPO_VOCAB_SIZE"])

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def readrows(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def ranked_words(lang, preflight, sources):
    if lang=="epo":
        # Same held-out half reserved as reference in every bracketing decision.
        rows=(r for r in readrows(preflight/"target_holdout.jsonl") if int(key(r["id"]),16)%2==0)
        counts=collections.Counter(w for row in rows for w in row["tokens"])
    elif lang=="quc":
        url="https://raw.githubusercontent.com/UniversalDependencies/UD_Kiche-IU/r2.17/quc_iu-ud-test.conllu"
        req=urllib.request.Request(url,headers={"User-Agent":"Esperanto lexical audit"})
        with urllib.request.urlopen(req,timeout=120) as response:
            data=response.read()
        sources["quc"]={"url":url,"sha256":hashlib.sha256(data).hexdigest()}
        counts=collections.Counter()
        for line in data.decode("utf-8").splitlines():
            if not line or line.startswith("#"): continue
            fields=line.split("\t")
            if not fields[0].isdigit() or fields[3] in ("PUNCT","SYM","PROPN"): continue
            w=unicodedata.normalize("NFC",fields[1].casefold()).replace("’","ʼ").replace("'","ʼ")
            if re.fullmatch(r"[^\W\d_]+(?:ʼ[^\W\d_]*)*",w): counts[w]+=1
    else:
        meta={}
        counts=collections.Counter(w for _,s in sentences(lang,meta) for w in tokens(s))
        sources[lang]=meta
    return sorted(counts.items(),key=lambda x:(-x[1],x[0]))[:50000]

def phonetic(lang, words, model_lang):
    for pos in range(0,len(words),250):
        part=words[pos:pos+250]
        def call(text):
            p=subprocess.run(["espeak-ng","-q","--ipa=1","-v",VOICES[lang],"--stdin"],input=text+"\n",text=True,capture_output=True,check=True)
            return p.stdout
        lines=call("\n".join(w for w,c in part)).splitlines()
        if len(lines)!=len(part): lines=[call(w).strip() for w,c in part]
        for (word,count),raw in zip(part,lines):
            raw=re.sub(r"[\sˈˌː_\u200d\u200c]","",raw).replace("g","ɡ")
            try:
                seq=IpaSequence(model_lang,raw)
                _=seq.feature_matrix
                if g.min_word_length<=len(seq)<=g.max_word_length:
                    yield str(seq),{"language":lang,"word":word,"frequency":count}
            except (ValueError,KeyError,AttributeError,RuntimeError):
                continue

def build_vocab(a,model_lang):
    sources={}
    langs=ROMANCE if a.reference=="rom" else [a.reference]
    ranked={l:ranked_words(l,a.preflight,sources) for l in langs}
    for l in langs:
        p=subprocess.run(["espeak-ng","-q","--ipa=1","-v",VOICES[l],"--stdin"],input=ranked[l][0][0]+"\n",text=True,capture_output=True,check=True)
        assert p.stdout.strip(), ("missing or empty voice",l)
    pools={l:iter(phonetic(l,ranked[l],model_lang)) for l in langs}
    selected={}
    allocation=collections.Counter()
    active=set(langs)
    while len(selected)<N and active:
        for l in langs:
            if l not in active: continue
            for ipa,info in pools[l]:
                if ipa in selected:
                    selected[ipa]["aliases"].append(info)
                    continue
                selected[ipa]={"primary":info,"aliases":[info]}
                allocation[l]+=1
                break
            else:
                active.remove(l)
            if len(selected)==N: break
    assert len(selected)==N, ("insufficient valid independent reference candidates",a.reference,len(selected))
    vocab=a.out/"reference.stems"
    vocab.write_text("".join(f"{model_lang};0~{len(v['primary']['word'])-1}@{v['primary']['word']}:{{{ipa}}};{v['primary']['word']}\n" for ipa,v in sorted(selected.items())),encoding="utf-8")
    (a.out/"vocab-provenance.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    return selected,sources,dict(allocation)

def make_corpus(path,rows,allowed=None,limit=None,unique=False):
    counts=collections.Counter()
    chosen=set()
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(COLS)
        for row in rows:
            for w in row["tokens"]:
                counts["seen"]+=1
                if unique and w in chosen: continue
                if not g.min_word_length<=len(w)<=g.max_word_length or (allowed is not None and not set(w)<=allowed):
                    counts["unsupported"]+=1;continue
                ipa=target_ipa("epo",w)
                if not ipa: counts["unsupported"]+=1;continue
                chosen.add(w)
                writer.writerow((counts["written"],0,f"epo;{w};{{{ipa}}}","","","","",""))
                counts["written"]+=1
                if limit is not None and counts["written"]>=limit:
                    return dict(counts),chosen
    return dict(counts),chosen


SEED=83017
CAL_N=1000
TEST_N=5000
SCHEDULE=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper","context_weight","er","ins_del_cost")
COUNTERS=("round","total_step","check","eval","save")

def family(w):
    # Conservative morphological proxy, not a full linguistic root analyser.
    for ending in ("ojn","ajn","oj","aj","on","an","as","is","os","us","o","a","e","i","u"):
        if w.endswith(ending) and len(w)-len(ending)>=3:
            return w[:-len(ending)]
    return w

def eligible(w):
    return (g.min_word_length <= len(w) <= g.max_word_length
            and target_ipa("epo",w) is not None)

def prepare_target(a):
    # Fixed preflight snapshot. Split by surface type, approximate family and IPA.
    train_rows=list(readrows(a.preflight/"target_train.jsonl"))
    hold_rows=[r for r in readrows(a.preflight/"target_holdout.jsonl") if int(key(r["id"]),16)%2==1]
    train_words={w for r in train_rows for w in r["tokens"] if eligible(w)}
    allowed=set("".join(train_words))
    hold_words={w for r in hold_rows for w in r["tokens"] if eligible(w) and set(w)<=allowed}
    # One representative per morphological family and phonetic type across both evaluation splits.
    chosen=[]; fams=set(); ipas=set()
    for w in sorted(hold_words,key=lambda w:(key("v2-eval:"+w),w)):
        f,p=family(w),target_ipa("epo",w)
        if f in fams or p in ipas: continue
        chosen.append(w);fams.add(f);ipas.add(p)
        if len(chosen)==CAL_N+TEST_N: break
    assert len(chosen)==CAL_N+TEST_N, ("insufficient independent evaluation types",len(chosen))
    train=sorted((w for w in train_words if family(w) not in fams and target_ipa("epo",w) not in ipas),key=lambda w:(key("v2-train:"+w),w))
    cal=chosen[:CAL_N];test=chosen[CAL_N:]
    assert len(train)>=10000, ("insufficient remaining training types",len(train))
    assert set("".join(chosen))<=set("".join(train)), "evaluation introduces unseen orthographic characters"
    def write(name,ws):
        path=a.out/name
        with path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f,delimiter="\t",lineterminator="\n");writer.writerow(COLS)
            for i,w in enumerate(ws):
                writer.writerow((i,0,f"epo;{w};{{{target_ipa('epo',w)}}}","","","","",""))
    for i,ws in enumerate((train,cal,test)):
        for other in (train,cal,test)[i+1:]:
            assert not set(ws)&set(other)
            assert not {family(w) for w in ws}&{family(w) for w in other}
            assert not {target_ipa("epo",w) for w in ws}&{target_ipa("epo",w) for w in other}
    for name,ws in (("corpus.tsv",train),("calibration.tsv",cal),("holdout.tsv",test)):write(name,ws)
    return {"training_types":len(train),"calibration_types":len(cal),"holdout_types":len(test),
        "split":"surface forms, broad IPA and conservative inflection-stripped family disjoint",
        "source_train_types_before_exclusion":len(train_words),"eligible_holdout_types":len(hold_words),
        "training_fraction_note":"same initial 10% sentence subset, then remove evaluation families; no exact 10% type claim"}

def setup(a):
    model_lang="epo_ref" if a.reference=="epo" else a.reference
    root=a.out if a.mode=="prepare" else a.prepared
    corpus=root/"corpus.tsv";vocab=root/"reference.stems"
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),
        "--log_dir",str(a.out/"model"),"--lost_lang","epo","--known_lang",model_lang,
        "--char_per_batch","80","--accum_gradients","5","--eval_interval","100","--check_interval","100",
        "--no_save_alignment","--bij_reg_hyper","100","--random_seed","83017","--segmented","--span_candidates","oracle_word",
        "--min_word_length","1","--max_word_length",os.environ["EPO_MAXLEN"]]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors();register_tensor_cls(LogTensor);parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);set_random_seeds(SEED)
    assert g.segmented and g.span_candidates=="oracle_word" and g.num_steps==3000
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    return model_lang

def prepare(a,model_lang):
    split=prepare_target(a)
    selected,sources,allocation=build_vocab(a,model_lang)
    manifest={"protocol":"lexical-disjoint-v2","reference":a.reference,"vocab_size":N,"seed":SEED,
        "source_manifest":json.loads((a.preflight/"manifest.json").read_text()),"sources":sources,
        "allocation":allocation,"split":split,"gold_in_training":False,"segmented":True,
        "files":{n:digest(a.out/n) for n in ("corpus.tsv","calibration.tsv","holdout.tsv","reference.stems","vocab-provenance.json")},
        "self_control_note":"independent reference vocabulary may include evaluation words intentionally; no target-side training overlap"}
    (a.out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2))
    print("DISJOINT_V2_PREFLIGHT",json.dumps(manifest,sort_keys=True),flush=True)

def train(a,model_lang):
    manifest=json.loads((a.prepared/"manifest.json").read_text())
    assert manifest["reference"]==a.reference and manifest["vocab_size"]==N
    for n,h in manifest["files"].items(): assert digest(a.prepared/n)==h,n
    selected=json.loads((a.prepared/"vocab-provenance.json").read_text())
    labels_path=a.prepared/"etym-gold.json"
    if labels_path.is_file():
        gold={w:set(v) for w,v in json.loads(labels_path.read_text()).items()}
    else:
        gold={w:{ipa} for w,ipa in json.loads((a.prepared/"gold-ipa.json").read_text()).items()}
    assert all(v and v <= selected.keys() for v in gold.values()), "Input lexicon missing documented alternatives"
    print("EPO_TRAIN_ALIGNMENT", "one2two" if g.one2two else "standard",flush=True)
    print("EPO_LEXICON_GATE_PASS",len(gold),flush=True)
    CharSetFactory().get_char_set([v["primary"]["word"] for v in selected.values()],model_lang,False)
    manager=ExtractManager();trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==N
    assert len(loader.dataset)==manifest["split"]["training_types"]
    datasets=[(split,AlignedDataset(AlignedCorpus.from_tsv("epo",model_lang,a.prepared/name)),n)
        for split,name,n in (("calibration","calibration.tsv",CAL_N),("holdout","holdout.tsv",TEST_N))]
    assert all(len(ds)==n for _,ds,n in datasets)
    vocab_ipa=[str(v) for v in manager.evaluator.vocab]
    assert len(vocab_ipa)==N and all(v in selected for v in vocab_ipa)
    (a.out/"rank-vocab.json").write_text(json.dumps([{"ipa":v,**selected[v]} for v in vocab_ipa],ensure_ascii=False))
    def fingerprint():
        state,pending=rng_state(),sampler.pending
        try: batches=[sampler.next_indices() for _ in range(12)]
        finally: restore_rng(state);sampler.pending=pending
        return hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    index={v:k for k,v in enumerate(vocab_ipa)}
    gold_columns={w:[index[v] for v in sorted(vs)] for w,vs in gold.items()}
    def observe(step):
        assert step==0
        saved=rng_state();was_training=manager.model.training
        manager.model.eval()
        rows=[];summary={};missing=[]
        shard=os.environ.get("EPO_GATE_SHARD")
        if shard is not None:
            shard=int(shard)
            assert shard in (0,1)
        selection={}
        try:
            with torch.no_grad():
                for split,ds,size in datasets:
                    with (a.prepared/(split+".tsv")).open(encoding="utf-8") as f:
                        expected=[row["lost_token"].split(";")[1] for row in csv.DictReader(f,delimiter="\t")]
                    assert len(expected)==size and len(set(expected))==size
                    annotated=[i for i,w in enumerate(expected) if w in gold]
                    ordered=lambda ids: sorted(ids,key=lambda i:(hashlib.sha256(("early-gate:"+expected[i]).encode()).hexdigest(),expected[i]))
                    # All etymological annotations, or a deterministic sample of self-control labels.
                    idx=ordered(annotated) if labels_path.is_file() else ordered(annotated)[:256]
                    idx+=ordered([i for i,w in enumerate(expected) if w not in gold])[:32]
                    idx=sorted(set(idx))
                    assert idx
                    if shard is not None:
                        selection[split]=dict(total=len(idx),sha256=hashlib.sha256(json.dumps(idx).encode()).hexdigest())
                        idx=idx[shard::2]
                    counts=collections.Counter()
                    max_delta=0.0
                    for pos in idx:
                        batch=collate_aligned_dataset_items([ds[pos]]).cuda()
                        assert len(batch.sentences)==1 and len(batch.sentences[0].words)==1
                        form=batch.sentences[0].words[0].lost_token.form
                        assert form==expected[pos],(split,pos,form,expected[pos])
                        model=manager.model
                        def raw_matches():
                            vocab=batch.known_vocab
                            emb=model._get_repr(batch)
                            costs=model._get_costs(vocab.indexed_segments,emb)
                            spans=model.span_proposer(batch.unit_id_seqs,batch.lengths,batch.sentences)
                            matches=model._get_matches(costs,spans,vocab.vocab_length)
                            return model._get_extracted(matches,spans,len(vocab)).matches.raw_ll.rename(None).cpu()
                        j=len(form)-g.min_word_length
                        with patch.dict(os.environ,{"EPO_FULL_EVAL":"0"}):
                            old=raw_matches()[0,0,j,:]
                            if pos==idx[0]:
                                original=manager.model(batch).extracted.matches.raw_ll.rename(None).cpu()[0,0,j,:]
                                assert torch.allclose(old,original,equal_nan=True),("raw parity",split,form)
                        with patch.dict(os.environ,{"EPO_FULL_EVAL":"1"}):
                            new=raw_matches()[0,0,j,:]
                        ov=torch.isfinite(old)&(old>-9999)
                        nv=torch.isfinite(new)&(new>-9999)
                        common=ov&nv
                        delta=(new[common]-old[common]).abs()
                        maximum=float(delta.max()) if delta.numel() else 0.0
                        max_delta=max(max_delta,maximum)
                        counts["rows"]+=1
                        counts["old_valid"]+=int(ov.sum())
                        counts["new_valid"]+=int(nv.sum())
                        counts["lost_previously_valid"]+=int((ov&~nv).sum())
                        counts["newly_valid"]+=int((nv&~ov).sum())
                        counts["common_scores_changed_gt_1e-5"]+=int((delta>1e-5).sum())
                        row=dict(split=split,form=form,old_valid=int(ov.sum()),new_valid=int(nv.sum()),common_score_max_abs_delta=maximum)
                        if form in gold:
                            cols=gold_columns[form]
                            counts["annotated"]+=1
                            counts["gold_alternatives"]+=len(cols)
                            for tag,score,valid in (("old",old,ov),("new",new,nv)):
                                reachable=[k for k in cols if bool(valid[k])]
                                counts[tag+"_any_gold"]+=bool(reachable)
                                counts[tag+"_all_gold"]+=len(reachable)==len(cols)
                                counts[tag+"_reachable_alternatives"]+=len(reachable)
                                order=torch.argsort(score.masked_fill(~valid,float("-inf")),descending=True,stable=True).tolist()
                                rank=min((order.index(k)+1 for k in reachable),default=0)
                                row[tag+"_rank"]=rank
                                for k in (1,5,10): counts[tag+"_top"+str(k)]+=int(0<rank<=k)
                                if tag=="new" and len(reachable)!=len(cols):
                                    missing.append((split,form,[vocab_ipa[k] for k in cols if k not in reachable]))
                        rows.append(row)
                        if counts["rows"]%32==0: print("EARLY_GATE_PROGRESS",split,counts["rows"],len(idx),flush=True)
                    summary[split]=dict(counts,available_annotated=len(annotated),sampled_annotated=sum(expected[i] in gold for i in idx),common_score_max_abs_delta=max_delta)
                result=dict(step=step,reference=a.reference,scope="deterministic zero-update diagnostic; all annotated etymology cases; sampled self-control; up to 32 unannotated cases per split",summary=summary,missing=missing)
                if shard is not None:
                    result.update(shard=shard,selection=selection,manifest_sha256=digest(a.prepared/"manifest.json"),
                                  next_batches=fingerprint(),vocabulary_sha256=digest(a.out/"rank-vocab.json"))
                (a.out/"early-gate.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
                (a.out/"early-gate-rows.json").write_text(json.dumps(rows,ensure_ascii=False))
                print("EARLY_GATE_RESULT",json.dumps(result,ensure_ascii=False),flush=True)
                assert not missing,("unreachable annotated alternatives",len(missing),missing[:12])
                assert sum(v.get("lost_previously_valid",0) for v in summary.values())==0,"Repair loses previously valid candidates"
                print("EARLY_GATE_PASS" if shard is None else "EARLY_GATE_SLICE_PASS",flush=True)
        finally:
            restore_rng(saved);manager.model.train(was_training)
    def do_train(dl_reg):
        if a.start:
            state=torch.load(a.resume,map_location="cpu")
            assert state["memory_profile"]=="80x5" and state["protocol"]=="lexical-disjoint-v2" and state["manifest"]==manifest and state["step"]==a.start
            trainer.model.load_state_dict(state["model"],strict=True);trainer.optimizer.load_state_dict(state["optimizer"])
            for k,v in state["schedule"].items():setattr(trainer,k,v)
            for k,v in state["counters"].items():trainer.tracker[k]._pbar.count=v
            sampler.pending=state["pending"];sampler.batch_digest=state["batch_digest"]
            restore_rng(state["rng"]);set_argument("bij_reg_hyper",state["bij_weight"],_force=True)
            assert trainer.global_step==a.start and fingerprint()==state["next_batches"]
            print("DISJOINT_V2_RESUME_GATE_PASS",a.start,flush=True)
        else:
            torch.empty((),dtype=torch.int64).random_()
        if os.environ.get("EPO_PHASE")=="eval":
            observe(a.start)
            print("EPO_REPAIRED_EVAL_COMPLETE",a.start,flush=True)
            raise SystemExit(0)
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
        state={"memory_profile":"80x5","protocol":"lexical-disjoint-v2","manifest":manifest,"step":a.stop,"model":trainer.model.state_dict(),
            "optimizer":trainer.optimizer.state_dict(),"schedule":{k:getattr(trainer,k) for k in SCHEDULE},
            "counters":{k:trainer.tracker[k].value for k in COUNTERS},"rng":rng_state(),"pending":sampler.pending,
            "batch_digest":sampler.batch_digest,"next_batches":fingerprint(),"bij_weight":float(g.bij_reg_hyper)}
        torch.save(state,a.out/"checkpoint.pt")
        (a.out/"training-diagnostics.json").write_text(json.dumps(stats))
        print("DISJOINT_V2_STAGE_COMPLETE",a.stop,flush=True)
        raise SystemExit(0)
    with patch.object(trainer,"train",do_train),patch.object(loader,"get_next_batch",sampler.next_batch):manager.run()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["prepare","train"],required=True)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--prepared",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",choices=["epo","fra","ita","lat","deu","rus","tur","fin","rom"],required=True)
    p.add_argument("--start",type=int,default=0);p.add_argument("--stop",type=int,default=500)
    p.add_argument("--resume",type=Path)
    a=p.parse_args()
    for k in ("preflight","prepared","out","resume"):
        if getattr(a,k):setattr(a,k,getattr(a,k).resolve())
    a.out.mkdir(parents=True,exist_ok=False)
    model_lang=setup(a)
    if a.mode=="prepare":prepare(a,model_lang)
    else:
        assert bool(a.resume)==bool(a.start) and 0<=a.start<a.stop<=3000 and a.stop-a.start in (1,4,15,20,80,100)
        train(a,model_lang)
