"""Minimal input adapter for the unchanged Gothic span-pilot model.
No cognate labels are fabricated; exports blind C candidates, not A@k."""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch

import torch
from dev_misc.arglib import g, parse_args, show_args, set_argument
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager
from xib.aligned_corpus.ipa_sequence import IpaSequence
from xib.aligned_corpus.char_set import CharSetFactory
from run_gothic_full_native import ResumableSampler, detached
from gothic_span_pilot_eval import top_pairs

VOICE = {"epo":"eo", "fra":"fr", "fin":"fi", "tur":"tr"}
COLS = ("sentence_idx","word_idx","lost_token","lost_lemma","known_tokens",
        "known_lemmas","lost_stems","known_stems")

@lru_cache(None)
def target_ipa(lang, form):
    # Target is unsegmented orthographic input in FinalPgm, not known IPA.
    # The required IPA metadata uses a broad, deterministic transliteration.
    table = {"c":"k" if lang=="qya" else "ts", "q":"k", "x":"ks", "j":"j",
             "y":"j", "g":"ɡ", "ĉ":"tʃ", "ĝ":"dʒ", "ĥ":"x", "ĵ":"ʒ",
             "ŝ":"ʃ", "ŭ":"w", "ñ":"ŋ", "þ":"θ", "ð":"ð", "w":"w"}
    s = "".join(table.get(c,c) for c in unicodedata.normalize("NFC",form))
    s = "".join(c for c in unicodedata.normalize("NFD",s) if not unicodedata.combining(c))
    if not re.fullmatch("[a-zɡʃʒŋθð]+",s):
        return None
    try:
        return str(IpaSequence(lang,s)) or None
    except (ValueError,KeyError):
        return None

def reference_ipa(lang, words):
    for pos in range(0,len(words),250):
        chunk=words[pos:pos+250]
        p=subprocess.run(["espeak-ng","-q","--ipa=1","-v",VOICE[lang],"--stdin"],
            input="\n".join(chunk)+"\n", text=True, capture_output=True, check=True)
        lines=p.stdout.splitlines()
        if len(lines)!=len(chunk):
            lines=[subprocess.run(["espeak-ng","-q","--ipa=1","-v",VOICE[lang],w],
                     text=True,capture_output=True,check=True).stdout.strip() for w in chunk]
        for word,raw in zip(chunk,lines):
            raw=re.sub(r"[\sˈˌː_\u200d\u200c]", "",raw).replace("g","ɡ")
            try:
                seq=IpaSequence(lang,raw)
                if 4<=len(seq)<=g.max_word_length:
                    yield word,str(seq)
            except (ValueError,KeyError):
                continue

def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    corpus=a.out/"corpus.tsv"; vocab=a.out/"reference.stems"
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),
                  "--log_dir",str(a.out/"model"),"--lost_lang",a.target,"--known_lang",a.reference,
                  "--char_per_batch","400","--accum_gradients","1","--eval_interval","100",
                  "--check_interval","100","--no_save_alignment","--bij_reg_hyper","100",
                  "--random_seed","83017"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors(); register_tensor_cls(LogTensor); parse_args(); show_args()
    torch.set_num_threads(4); torch.set_num_interop_threads(1); set_random_seeds(g.random_seed)
    assert g.char_per_batch==400 and g.accum_gradients==1 and g.input_format=="text"
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert g.span_candidates=="all" and g.num_steps==3000 and g.inference_mode=="old"
    words=(a.preflight/"reference_candidates.txt").read_text().splitlines()
    candidates={}
    for w,ipa in reference_ipa(a.reference,words):
        candidates.setdefault(ipa,w)
        if len(candidates)==633: break
    assert len(candidates)==633, len(candidates)
    vocab.write_text("".join(f"{a.reference};0~{len(w)-1}@{w}:{{{ipa}}};{w}\n"
                             for ipa,w in sorted(candidates.items())),encoding="utf-8")
    # Native corpus builds its known character set from annotated words.
    # Initialize it instead from the independent reference vocabulary; no gold.
    CharSetFactory().get_char_set(candidates.values(),a.reference,False)
    segments=0; used=0; rejected=0
    with corpus.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n"); writer.writerow(COLS)
        for line in (a.preflight/"target_train.jsonl").open(encoding="utf-8"):
            words=json.loads(line)["tokens"]
            block=[]; size=0
            def flush():
                nonlocal segments,used
                if size>=4:
                    for i,(w,ipa) in enumerate(block):
                        writer.writerow((segments,i,f"{a.target};{w};{{{ipa}}}","","","","",""))
                    segments+=1;used+=len(block)
            for w in words:
                ipa=target_ipa(a.target,w)
                if not ipa or len(w)>100: rejected+=1;continue
                if size+len(w)>100:
                    flush();block=[];size=0
                block.append((w,ipa));size+=len(w)
            flush()
    assert segments>0
    manifest={"target":a.target,"reference":a.reference,"segments":segments,
        "tokens":used,"rejected_untranscribable_tokens":rejected,"vocab_size":len(candidates),
        "gold_labels":0,"source":json.loads((a.preflight/"manifest.json").read_text()),
        "reference_ipa":"espeak-ng","target_input":"orthography; broad IPA metadata",
        "reference_units":"whole-word proxies for stems","steps":a.steps,
        "alpha":float(os.environ["GOTHIC_SPAN_PILOT_ALPHA"]),
        "bij_schedule":[[1,2000,100],[2001,3000,10]],
        "note":"No cognate gold: export C rankings and diagnostics only."}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("CONLANG_INPUT_GATE",segments,used,len(candidates),flush=True)
    manager=ExtractManager();trainer=manager.trainer
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==633
    stats=[]
    def observe(step):
        manager.model.eval()
        count=0
        with torch.no_grad(), (a.out/f"audit-c-{step}.jsonl").open("w") as f:
            for batch in manager.evaluator.dl:
                batch=batch.cuda()
                ret=manager.model(batch)
                records=manager.evaluator._get_annotations_for_batch(ret,batch)
                raw=ret.extracted.matches.raw_ll.rename(None).cpu()
                viable=ret.extracted.viable_spans.viable.rename(None).cpu()
                for i,record in enumerate(records):
                    n=int(batch.lengths[i].item())
                    starts=sorted({span.start+d for pred in record.pred.segments
                                   for span in pred.single_segments for d in (-1,0,1)
                                   if 0<=span.start+d<n})
                    pool={}
                    for start in starts:
                        ix=[j for j in range(raw.shape[2]) if start+j+g.min_word_length<=n
                            and bool(viable[i,start,j])]
                        if ix:
                            pairs,_=top_pairs(raw[i],None,g.min_word_length,start,ix,False)
                            pool[int(start)]=[{"start":int(s),"end":int(e),"ipa":str(manager.evaluator.vocab[v]),
                                         "word":candidates.get(str(manager.evaluator.vocab[v])),
                                         "score":float(raw[i,s,e-s+1-g.min_word_length,v])}
                                        for s,e,v in pairs]
                    f.write(json.dumps({"sentence":str(record.sentence),"candidates":pool},
                                       ensure_ascii=False)+"\n")
                    count+=1
                    if count>=100: break
                if count>=100:break
        print("AUDIT_C_CANDIDATES",step,count,flush=True)
    def train(dl_reg):
        # Native training step and sampler; only the pilot stopping point and
        # unlabeled reporting differ from the Gothic wrapper.
        torch.empty((),dtype=torch.int64).random_()
        observe(0)
        while trainer.global_step<a.steps:
            if trainer.global_step == 2000:
                set_argument("bij_reg_hyper", 10.0, _force=True)
                assert g.bij_reg_hyper == 10.0
                print("BIJ_TRANSITION step=2000 100->10",flush=True)
            task=trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            m=trainer.train_one_step(loader)
            trainer.update(trainer.main_tname)
            step=trainer.global_step
            row={"step":step,"bij_weight":float(g.bij_reg_hyper)}
            for name in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg"):
                row[name]=float(getattr(m,name).mean)
                assert math.isfinite(row[name]),row
            stats.append(row)
            if step==1 or step%10==0:
                print("CONLANG_PROGRESS",json.dumps(row),flush=True)
                (a.out/"metrics.json").write_text(json.dumps(stats))
            if step%100==0 or step==a.steps:
                torch.save({"step":step,"model":trainer.model.state_dict(),
                    "optimizer":trainer.optimizer.state_dict()},a.out/"checkpoint.pt")
                observe(step)
        (a.out/"metrics.json").write_text(json.dumps(stats))
    with patch.object(trainer,"train",train),patch.object(loader,"get_next_batch",sampler.next_batch):
        manager.run()
    trainer.metric_writer.close()
    print("CONLANG_TRAIN_COMPLETE",a.steps,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--steps",type=int,default=3000)
    a=p.parse_args();a.out=a.out.resolve();a.preflight=a.preflight.resolve()
    main(a)
