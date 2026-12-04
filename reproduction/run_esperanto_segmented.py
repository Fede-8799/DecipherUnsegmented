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

VOICES = {"epo":"eo","fra":"fr","ita":"it","lat":"la","deu":"de","rus":"ru","tur":"tr","quc":"quc","spa":"es","por":"pt","ron":"ro","cat":"ca"}
ROMANCE = ["fra","ita","spa","por","ron","cat"]
N=633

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
    return sorted(counts.items(),key=lambda x:(-x[1],x[0]))[:10000]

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

def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    # Keep target and reference charset identities separate even for self-control.
    model_lang="epo_ref" if a.reference=="epo" else a.reference
    corpus=a.out/"corpus.tsv";vocab=a.out/"reference.stems"
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),
        "--log_dir",str(a.out/"model"),"--lost_lang","epo","--known_lang",model_lang,
        "--char_per_batch","400","--accum_gradients","1","--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper","100",
        "--random_seed","83017","--segmented","--span_candidates","oracle_word"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors();register_tensor_cls(LogTensor);parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);set_random_seeds(g.random_seed)
    assert g.segmented and g.span_candidates=="oracle_word" and g.num_steps==3000
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    selected,sources,allocation=build_vocab(a,model_lang)
    CharSetFactory().get_char_set([v["primary"]["word"] for v in selected.values()],model_lang,False)
    train_counts,train_types=make_corpus(corpus,readrows(a.preflight/"target_train.jsonl"),unique=True)
    assert len(train_types)>250
    allowed=set("".join(train_types))
    # Sentence-disjoint holdout, reference-sentence-disjoint for self-control too.
    # Include unseen types where possible, retain seen/unseen flag per record.
    heldout=a.out/"holdout.tsv"
    hold_counts,hold_types=make_corpus(heldout,(r for r in readrows(a.preflight/"target_holdout.jsonl") if int(key(r["id"]),16)%2==1),allowed=allowed,limit=500,unique=True)
    assert len(hold_types)==500
    manifest={"reference":a.reference,"source_manifest":json.loads((a.preflight/"manifest.json").read_text()),"sources":sources,
        "train_counts":train_counts,"holdout_counts":hold_counts,"train_sha256":digest(corpus),"holdout_sha256":digest(heldout),
        "vocab_sha256":digest(vocab),"allocation":allocation,"vocab_size":N,
        "word_units":"whole surface forms, not true stems","target":"original orthography",
        "segmented":True,"span_candidates":"oracle_word","gold_in_training":False,"steps":3000,
        "holdout_note":"sentence-disjoint; type overlap flagged; 500 unique eligible words","seed":83017,
        "control_warning":"Kiche native provenance and loanword status require independent annotation; IPA generated by eSpeak"}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("SEGMENTED_INPUT_GATE",json.dumps({"train":train_counts,"holdout":hold_counts,"allocation":allocation}),flush=True)
    manager=ExtractManager();trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==N
    test_dataset=AlignedDataset(AlignedCorpus.from_tsv("epo",model_lang,heldout))
    assert len(test_dataset)==500
    vocab_ipa=[str(v) for v in manager.evaluator.vocab]
    assert all(ipa in selected for ipa in vocab_ipa)
    (a.out/"rank-vocab.json").write_text(json.dumps([{"ipa":ipa,**selected[ipa]} for ipa in vocab_ipa],ensure_ascii=False))
    train_dataset=manager.evaluator.dl.dataset
    train_ix=sorted(range(len(train_dataset)),key=lambda i:key(str(train_dataset.data[i])))[:250]
    stats=[]
    def observe(step):
        manager.model.eval()
        n=0;self_gold=collections.Counter()
        with torch.no_grad(), (a.out/f"lexical-{step}.jsonl").open("w") as f:
            for split,ds,indices in [("train",train_dataset,train_ix),("holdout",test_dataset,range(len(test_dataset)))]:
                for pos in range(0,len(indices),16):
                    batch=collate_aligned_dataset_items([ds[i] for i in indices[pos:pos+16]]).cuda()
                    ret=manager.model(batch)
                    raw=ret.extracted.matches.raw_ll.rename(None).cpu()
                    if n==0:
                        alignment=ret.costs.alignment
                        maps={d:getattr(alignment,d).rename(None).cpu().tolist() for d in ("known2lost","lost2known") if getattr(alignment,d,None) is not None}
                        (a.out/f"alignment-{step}.json").write_text(json.dumps({"matrices":maps,"lost_units":[str(x) for x in train_dataset.corpus.char_sets["epo"].id2unit],"known_units":[str(x) for x in manager.model.vocab.char_set.id2unit]},ensure_ascii=False))
                    for i,sentence in enumerate(batch.sentences):
                        assert len(sentence.words)==1
                        form=sentence.words[0].lost_token.form
                        length=len(form);j=length-g.min_word_length
                        scores=raw[i,0,j,:]
                        valid=torch.isfinite(scores)&(scores>-9999)
                        ranked=[v for v in torch.argsort(scores.masked_fill(~valid,float("-inf")),descending=True,stable=True).tolist() if bool(valid[v])]
                        assert ranked, ("no valid candidates",form,step)
                        row={"split":split,"form":form,"seen_in_train":form in train_types,"ranked_ids":ranked,"scores":[float(scores[v]) for v in ranked]}
                        if a.reference=="epo":
                            # Exact orthographic self-retrieval, not an etymology score.
                            correct=[v for v in ranked if any(x["word"]==form for x in selected[vocab_ipa[v]]["aliases"])]
                            row["self_rank"]=min([ranked.index(v)+1 for v in correct],default=0)
                            self_gold[f"{split}_total"]+=1
                            self_gold[f"{split}_covered"]+=bool(correct)
                            for k in (1,5,10):
                                self_gold[f"{split}_top{k}"]+=int(0<row["self_rank"]<=k)
                        f.write(json.dumps(row,ensure_ascii=False)+"\n");n+=1
        print("LEXICAL_CHECKPOINT",step,n,json.dumps(dict(self_gold)),flush=True)
        (a.out/f"self-metrics-{step}.json").write_text(json.dumps(dict(self_gold)))
    def train(dl_reg):
        torch.empty((),dtype=torch.int64).random_()
        observe(0)
        while trainer.global_step<a.steps:
            if trainer.global_step==2000: set_argument("bij_reg_hyper",10.0,_force=True)
            task=trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            m=trainer.train_one_step(loader);trainer.update(trainer.main_tname)
            step=trainer.global_step
            row={"step":step,"bij_weight":float(g.bij_reg_hyper)}
            for name in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg"):
                row[name]=float(getattr(m,name).mean);assert math.isfinite(row[name]),row
            stats.append(row)
            if step==1 or step%10==0:
                print("SEGMENTED_PROGRESS",json.dumps(row),flush=True)
                (a.out/"metrics.json").write_text(json.dumps(stats))
            if step%500==0 or step==a.steps:
                torch.save({"step":step,"model":trainer.model.state_dict(),"optimizer":trainer.optimizer.state_dict()},a.out/"checkpoint.pt")
                observe(step)
        print("SEGMENTED_TRAIN_COMPLETE",a.steps,flush=True)
        raise SystemExit(0)
    with patch.object(trainer,"train",train),patch.object(loader,"get_next_batch",sampler.next_batch):
        manager.run()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",choices=["epo","fra","ita","lat","deu","rus","tur","quc","rom"],required=True)
    p.add_argument("--steps",type=int,default=3000)
    a=p.parse_args();a.out=a.out.resolve();a.preflight=a.preflight.resolve()
    main(a)
