"""Blind Latin/Naibbe control, no Voynich data.

Naibbe implementation: Michael A. Greshko (2025), Cryptologia,
doi:10.1080/01611194.2025.2566408, upstream revision pinned in workflow.
This script calls the unmodified published encryptor, not an imitation.
"""
import argparse, collections, csv, hashlib, importlib.util, io, json, math, os, random, re, sys
from pathlib import Path
from unittest.mock import patch

import torch
from dev_misc.arglib import g, parse_args
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from dev_misc.trainlib.logger import create_logger
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager
from xib.aligned_corpus.corpus import Stem, Word
from xib.aligned_corpus.char_set import CharSetFactory
from xib.aligned_corpus.dataset import AlignedDataset
from xib.aligned_corpus.corpus import AlignedCorpus
from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
from rebuild_gothic_independent import check_ipa, stem, word, COLUMNS
from run_gothic_full_native import ResumableSampler

SEED=83017
ALPHABET="abcdefghilmnopqrstuvxyz"
ARMS={"simple-native":("simple",10),"naibbe-native":("naibbe",10),"naibbe-extended":("naibbe",40)}
NAIBBE_REV="5145f526b52741a6dca14201147f687e62c7162e"
LATIN_REV="1e7ccf28653543f8569c041fbdd9e70f9ab9e352"
CLTK_REV="ea86177de11b7d9ea63a5a26028c9d86a8c944a2"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return hashlib.sha256((str(SEED)+":"+s).encode()).hexdigest()
def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
def load_upstream(path):
    cwd=Path.cwd()
    try:
        os.chdir(path)
        spec=importlib.util.spec_from_file_location("published_naibbe",path/"naibbe.py")
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    finally:os.chdir(cwd)
    return mod
def read_conllu(path,clean):
    out=[];words=[];sid=None
    for line in path.read_text(encoding="utf-8").splitlines()+[""]:
        if line.startswith("# sent_id = "):sid=line[12:]
        elif re.match(r"^\d+\t",line):
            w=clean(line.split("\t")[1])
            if w:words.append(w)
        elif not line.strip() and words:
            if sid and all(set(w)<=set(ALPHABET) for w in words):
                out.append((sid,words))
            words=[];sid=None
    assert len({sid for sid,_ in out})==len(out)
    return out
def tsv(p,rows):
    # The original model sees cipher characters (input_format=text).
    # The IPA field is solely mandatory parser metadata, never phonetic evidence.
    glyphs={"g":"ɡ","q":"kʷ","x":"ks","c":"k","y":"j","v":"v"}
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n");w.writerow(COLUMNS)
        for i,form in enumerate(rows):
            assert form.isalpha() and 4<=len(form)<=100
            ipa,n=check_ipa("enc","".join(glyphs.get(c,c) for c in form))
            assert ipa and n
            value=word("enc",form,ipa)
            assert Word.from_saved_string(value).form==form
            w.writerow((i,0,value,"","","","",""))
def prepare(a):
    create_logger(log_level="WARNING")
    a.out.mkdir(parents=True,exist_ok=False);inputs=a.out/"inputs";inputs.mkdir();gold=a.out/"gold";gold.mkdir()
    mod=load_upstream(a.naibbe.resolve())
    train_all=read_conllu(a.train,mod.clean_line);test_all=read_conllu(a.test,mod.clean_line)
    assert not {s for s,_ in train_all}&{s for s,_ in test_all}
    ref=[(s,w) for s,w in train_all if int(key(s),16)%3!=0]
    train=sorted([(s,w) for s,w in train_all if int(key(s),16)%3==0],key=lambda x:key(x[0]))[:300]
    test=sorted(test_all,key=lambda x:key(x[0]))[:150]
    assert len(train)>=100 and len(test)>=100
    # Reference vocabulary independent of ciphertext sentences. Surface word forms,
    # serialized using native stem file format, not claimed to be morphological roots.
    from cltk.phonology.latin.transcription import Transcriber
    tr=Transcriber(dialect="Classical",reconstruction="Allen")
    freqs=collections.Counter(w for _,ws in ref for w in ws)
    selected={};rejected=collections.Counter()
    for form,count in sorted(freqs.items(),key=lambda x:(-x[1],x[0])):
        if not 4<=len(form)<=10:continue
        try:
            raw=tr.transcribe(form,macronize=False,syllabify=False,accentuate=False)
            raw=str(raw).strip("[]/ ").replace("'","").replace("g","ɡ").replace(":","ː").replace("ˈ","").replace("ˌ","").replace(".","").replace("lˠ","l")
            ipa,n=check_ipa("lat",raw)
            if not ipa or not 4<=n<=10:raise ValueError("IPA length or inventory")
        except (ValueError,KeyError,AttributeError,AssertionError,TypeError) as e:
            rejected[type(e).__name__]+=1;continue
        if ipa in selected:selected[ipa]["aliases"].append(form);continue
        if len(selected)<600:selected[ipa]={"form":form,"aliases":[form],"freq":count}
    assert len(selected)==600,len(selected)
    form_to_ipa={f:ipa for ipa,v in selected.items() for f in v["aliases"]}
    vocab=inputs/"lat.stems"
    vocab.write_text("".join(stem("lat",v["form"],v["form"],0,ipa)+"\n" for ipa,v in selected.items()),encoding="utf-8")
    dump(gold/"vocab-aliases.json",selected)
    perm=list(ALPHABET);random.Random(SEED).shuffle(perm);sub=dict(zip(ALPHABET,perm))
    assert len(sub)==len(set(sub.values()))
    dump(gold/"simple-key.json",sub)
    # Original cipher output tokens correspond to respaced plaintext unigrams
    # and bigrams. The reverse dictionary verifies the published output without
    # sharing the key, plaintext, or offsets with the model.
    rev=collections.defaultdict(set);pre=collections.defaultdict(set);suf=collections.defaultdict(set)
    for code,glyph in mod.placeholder_to_glyph.items():
        state,_,letter=code.split("_")
        {"unigram":rev,"prefix":pre,"suffix":suf}[state][glyph].add(letter)
    inv_ambiguity=0;total_ngrams=0
    reports={}
    for split,items in [("train",train),("holdout",test)]:
        simple_rows=[];naibbe_rows=[];truth=[];dropped_chars=0;cross_chunk_words=0;source_chars=0;source_words=0
        for sid,words in items:
            plain="".join(words);source_chars+=len(plain);source_words+=len(words)
            random.seed(int(key(split+sid),16))
            trace=io.StringIO()
            cipher=mod.encrypt_naibbe(plain,mod.naibbe_tables,mod.placeholder_to_glyph,use_78=mod.USE_78_CARD_DECK,pre_plaintext_file=trace)
            grams=trace.getvalue().split()
            assert "".join(grams)==plain and len(cipher)==len(grams)
            for ng,ct in zip(grams,cipher):
                if len(ng)==1:possible=rev[ct]
                else:possible={x+y for k in range(1,len(ct)) for x in pre.get(ct[:k],()) for y in suf.get(ct[k:],())}
                assert ng in possible,(sid,ng,ct)
                inv_ambiguity+=len(possible)!=1;total_ngrams+=1
                assert ct.isascii() and ct.isalpha() and ct.islower()
            # Shared chunk boundaries selected by the ciphertext length, not by
            # Latin word boundaries. The simple arm encodes precisely the same letters.
            ranges=[];start=0;size=0
            for i,c in enumerate(cipher):
                if size+len(c)>100:
                    ranges.append((start,i));start=i;size=0
                size+=len(c)
            if start<len(cipher):ranges.append((start,len(cipher)))
            ppos=[0];cpos=[0]
            for ng,ct in zip(grams,cipher):
                ppos.append(ppos[-1]+len(ng));cpos.append(cpos[-1]+len(ct))
            p_to_c=dict(zip(ppos,cpos))
            segments=[]
            for lo,hi in ranges:
                p0,p1=ppos[lo],ppos[hi];c0,c1=cpos[lo],cpos[hi]
                if p1-p0<4 or c1-c0<4:
                    dropped_chars+=p1-p0;continue
                ix=len(simple_rows)
                s="".join(sub[ch] for ch in plain[p0:p1]);n="".join(cipher[lo:hi])
                assert "".join({v:k for k,v in sub.items()}[ch] for ch in s)==plain[p0:p1]
                simple_rows.append(s);naibbe_rows.append(n)
                segments.append((ix,p0,p1,c0,c1))
            pos=0
            for form in words:
                a0,a1=pos,pos+len(form);pos=a1
                seg=next((x for x in segments if x[1]<=a0 and a1<=x[2]),None)
                if seg is None:
                    cross_chunk_words+=1;continue
                ix,p0,p1,c0,c1=seg
                nspan=[p_to_c[a0]-c0,p_to_c[a1]-c0] if a0 in p_to_c and a1 in p_to_c else None
                truth.append(dict(row=ix,sentence=sid,form=form,ipa=form_to_ipa.get(form),simple=[a0-p0,a1-p0],naibbe=nspan))
        assert len(simple_rows)==len(naibbe_rows)>0
        for arm,rows in [("simple",simple_rows),("naibbe",naibbe_rows)]:tsv(inputs/(split+"-"+arm+".tsv"),rows)
        with (gold/(split+"-gold.jsonl")).open("w",encoding="utf-8") as f:
            for row in truth:f.write(json.dumps(row,ensure_ascii=False)+"\n")
        covered=[x for x in truth if x["ipa"]]
        stats=dict(sentences=len(items),source_chars=source_chars,source_words=source_words,chunk_count=len(simple_rows),
                   simple_chars=sum(map(len,simple_rows)),naibbe_chars=sum(map(len,naibbe_rows)),dropped_plain_chars=dropped_chars,
                   words_crossing_or_outside_chunks=cross_chunk_words,words_within_chunks=len(truth),in_reference_vocab=len(covered),
                   naibbe_word_boundaries_aligned=sum(x["naibbe"] is not None for x in covered),arms={})
        for arm,(field,limit) in ARMS.items():
            eligible=[x for x in covered if x[field] is not None and 4<=x[field][1]-x[field][0]<=limit]
            stats["arms"][arm]=dict(eligible=len(eligible),fraction_of_all_words=len(eligible)/source_words,
                                    fraction_of_vocab_covered=len(eligible)/max(1,len(covered)))
        reports[split]=stats
    manifest=dict(kind="known-answer Latin cipher control; no Voynich",seed=SEED,naibbe_revision=NAIBBE_REV,
        latin_revision=LATIN_REV,cltk_revision=CLTK_REV,cipher="published Naibbe; unmodified; original unigrams/bigrams and deck; spaces removed in decoder input",
        ref_vocab=600,reference_method="independent sentence partition of UD Latin Perseus train; exact surface forms, CLTK Allen Classical without inferred macrons; IPA length 4–10",
        ref_sentences=len(ref),reference_rejections=dict(rejected),gold_isolated=True,source_files={"train":sha(a.train),"test":sha(a.test)},
        arms=ARMS,stats=reports,ngram_inverse_ambiguity=inv_ambiguity,total_ngrams=total_ngrams)
    manifest["input_hashes"]={p.name:sha(p) for p in inputs.iterdir()}
    dump(inputs/"manifest.json",manifest)
    dump(gold/"manifest.json",manifest)
    print("NAIBBE_DATA_GATE_PASS",json.dumps(manifest,ensure_ascii=False),flush=True)
    assert reports["holdout"]["arms"]["simple-native"]["eligible"]>0
    assert reports["holdout"]["arms"]["naibbe-extended"]["eligible"]>0

def smoke(a):
    a.inputs=a.inputs.resolve();a.out=a.out.resolve()
    if a.gold:a.gold=a.gold.resolve()
    if a.resume:a.resume=a.resume.resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    a.out.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.inputs/"manifest.json").read_text())
    field,limit=ARMS[a.arm];corpus=a.inputs/("train-"+field+".tsv");vocab=a.inputs/"lat.stems"
    assert sha(corpus)==m["input_hashes"][corpus.name] and sha(vocab)==m["input_hashes"][vocab.name]
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),"--vocab_path",str(vocab),"--log_dir",str(a.out/"model"),
        "--lost_lang","enc","--known_lang","lat","--input_format","text","--span_candidates","all","--min_word_length","4",
        "--max_word_length",str(limit),"--char_per_batch","100","--accum_gradients","1","--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper","100","--random_seed",str(SEED)]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors();register_tensor_cls(LogTensor);parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);set_random_seeds(g.random_seed)
    assert not (g.segmented or g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    assert g.input_format=="text" and g.span_candidates=="all" and g.max_word_length==limit
    CharSetFactory().get_char_set([Stem.from_saved_string(x).full_form for x in vocab.read_text().splitlines()],"lat",False)
    manager=ExtractManager();trainer=manager.trainer;loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==600
    assert len(loader.dataset)==m["stats"]["train"]["chunk_count"]
    def score():
        # Evaluation only; never called during training. Native decoder sees the
        # heldout ciphertext, while external scoring uses the separate truth.
        truth=collections.defaultdict(list)
        for line in (a.gold/"holdout-gold.jsonl").read_text(encoding="utf-8").splitlines():
            row=json.loads(line);truth[row["row"]].append(row)
        held=a.inputs/("holdout-"+field+".tsv")
        assert sha(held)==m["input_hashes"][held.name]
        data=AlignedDataset(AlignedCorpus.from_tsv("enc","lat",held))
        assert len(data)==m["stats"]["holdout"]["chunk_count"]
        known=set(loader.dataset.corpus.char_sets["enc"].id2unit)
        vix={str(v):i for i,v in enumerate(manager.evaluator.vocab)}
        counts=collections.Counter()
        manager.model.eval()
        with torch.no_grad(), (a.out/"heldout-ranks.jsonl").open("w",encoding="utf-8") as f:
            for i in range(len(data)):
                rows=truth[i]
                eligible=[row for row in rows if row["ipa"] in vix and row[field] is not None and 4<=row[field][1]-row[field][0]<=limit]
                counts["eligible"]+=len(eligible)
                if not eligible:continue
                item=data[i]
                form=item.sentence.words[0].lost_token.form
                if not set(form)<=known:
                    counts["unseen_character_exclusions"]+=len(eligible);continue
                batch=collate_aligned_dataset_items([item]).cuda()
                ret=manager.model(batch)
                raw=ret.extracted.matches.raw_ll.rename(None).cpu()
                records=manager.evaluator._get_annotations_for_batch(ret,batch)
                spans={(seg.start,seg.end+1) for pred in records[0].pred.segments for seg in pred.single_segments}
                for row in eligible:
                    start,end=row[field];values=raw[0,start,end-start-4,:]
                    assert torch.isfinite(values).all() and (values>-9999).all()
                    rank=torch.argsort(values,descending=True,stable=True).tolist().index(vix[row["ipa"]])+1
                    blind=(start,end) in spans
                    counts["scored"]+=1
                    counts["decoded_exact_spans"]+=blind
                    for k in (1,5,10):
                        counts["oracle_top"+str(k)]+=rank<=k
                        counts["blind_top"+str(k)]+=blind and rank<=k
                    f.write(json.dumps(dict(row=i,form=row["form"],span=[start,end],rank=rank,decoded_exact_span=blind),ensure_ascii=False)+"\n")
                if i%50==0:print("NAIBBE_SCORE_PROGRESS",a.arm,i,dict(counts),flush=True)
        assert counts["eligible"]==m["stats"]["holdout"]["arms"][a.arm]["eligible"]
        assert counts["scored"]+counts["unseen_character_exclusions"]==counts["eligible"]
        assert counts["scored"]>0
        result=dict(arm=a.arm,counts=dict(counts),all_plaintext_words=m["stats"]["holdout"]["source_words"],
                    rates={k:counts[k]/counts["scored"] for k in ("decoded_exact_spans","oracle_top1","oracle_top5","oracle_top10","blind_top1","blind_top5","blind_top10")},
                    end_to_end_top10=counts["blind_top10"]/m["stats"]["holdout"]["source_words"],
                    random_oracle_top10=10/600,reference="phonetic form matches; homophones are aliases; exact ciphertext span required for blind scores")
        dump(a.out/"heldout-metrics.json",result)
        print("NAIBBE_SCORE_COMPLETE",json.dumps(result),flush=True)
    def run(dl_reg):
        if a.mode=="score":
            assert a.resume and a.gold
            state=torch.load(a.resume,map_location="cpu")
            assert state["arm"]==a.arm and state["source_sha"]==sha(corpus) and state["vocab_sha"]==sha(vocab)
            trainer.model.load_state_dict(state["model"],strict=True)
            for k,v in state["schedule"].items():setattr(trainer,k,v)
            score();return
        torch.empty((),dtype=torch.int64).random_()
        manager.model.eval()
        with torch.no_grad():
            scores=manager.model(sampler.next_batch()).extracted.matches.raw_ll.rename(None)
            assert torch.isfinite(scores).all() and (scores>-9999).any()
        for _ in range(a.steps):
            task=trainer.tracker.draw_task();assert dl_reg[task] is loader
            metrics=trainer.train_one_step(loader);trainer.update(trainer.main_tname)
            v={k:float(getattr(metrics,k).mean) for k in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg")}
            assert all(math.isfinite(x) for x in v.values())
            print("NAIBBE_PROGRESS",a.arm,trainer.global_step,json.dumps(v),flush=True)
        dump(a.out/"status.json",dict(arm=a.arm,steps=trainer.global_step,metrics=v,source_sha=sha(corpus),vocab_sha=sha(vocab),gold_loaded=False))
        if a.mode=="train":
            schedule=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper","context_weight","er","ins_del_cost")
            torch.save(dict(arm=a.arm,step=trainer.global_step,source_sha=sha(corpus),vocab_sha=sha(vocab),
                            model=trainer.model.state_dict(),schedule={k:getattr(trainer,k) for k in schedule}),a.out/"checkpoint.pt")
            print("NAIBBE_TRAIN_COMPLETE",a.arm,trainer.global_step,flush=True)
        else:print("NAIBBE_SMOKE_GATE_PASS",a.arm,trainer.global_step,flush=True)
    with patch.object(trainer,"train",run),patch.object(loader,"get_next_batch",sampler.next_batch):manager.run()
    trainer.metric_writer.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["prepare","smoke","train","score"],required=True)
    for arg in ("naibbe","train","test","inputs","out","gold","resume"):p.add_argument("--"+arg,type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--steps",type=int,default=1)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a)
    else:smoke(a)
