"""Independent Figure 4b reconstruction: fixed inputs, native decoder, staged full training."""
import argparse, csv, hashlib, json, math, os, sys
from pathlib import Path
from unittest.mock import patch
from functools import lru_cache

import torch
from dev_misc.arglib import g, parse_args, set_argument
from dev_misc.devlib import initiate
from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
from dev_misc.trainlib import set_random_seeds
from dev_misc.trainlib.logger import create_logger
from xib.cfg import reg
from xib.model.log_tensor import LogTensor
from xib.training.manager import ExtractManager
from xib.aligned_corpus.corpus import Stem, Word
from xib.aligned_corpus.char_set import CharSetFactory
from xib.aligned_corpus.transcriber import RuleBasedTranscriber
from rebuild_gothic_independent import check_ipa, stem, word, COLUMNS
from run_gothic_full_native import ResumableSampler, rng_state, restore_rng

TARGETS=dict(pgm=613,non=529,ang=627,lat=600,spa=600,hun=600,tur=600,eus=600)
THRESHOLDS=[1.0,.9,.8,.7,.6,.5,.4,.3]
SOURCE_RUN=48032297519
SOURCE_ARTIFACT=16153619825
SCHEDULE=("bij_reg","ent_reg","global_baseline","temperature","pr_hyper","context_weight","er","ins_del_cost")
COUNTERS=("round","total_step","check","eval","save")

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
def atomicsave(p,v):
    tmp=p.with_suffix(".tmp")
    torch.save(v,tmp)
    tmp.replace(p)

def prepare(source,out):
    create_logger(log_level="WARNING")
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((source/"frozen-lexica-manifest.json").read_text())
    assert manifest["all_targets_met"] and not manifest["exact_original_lists"]
    raw=source/"gothic-unsegmented.txt"
    chunks=raw.read_text(encoding="utf-8").splitlines()
    assert len(chunks)==3879 and sum(map(len,chunks))==245798
    assert digest(raw)=="775a31911e58a0704dddeb348d019585a1b706809baa1a77051a82cebfeef8cb"
    # The model consumes text, not the source IPA. The native TSV parser still
    # requires a syntactically valid IPA field. Supply deterministic broad
    # grapheme metadata, not contextual phonology over artificial word junctions.
    # Do not drop, split, or alter a single source grapheme.
    glyphs={"a":"a","b":"b","d":"d","e":"e","f":"f","g":"ɡ","h":"h","i":"i",
            "j":"j","k":"k","l":"l","m":"m","n":"n","o":"o","p":"p","q":"kʷ",
            "r":"r","s":"s","t":"t","u":"u","w":"w","x":"ks","y":"y","z":"z",
            "þ":"θ","ƕ":"hʷ"}
    alphabet=set("".join(chunks))
    assert alphabet<=set(glyphs), sorted(alphabet-set(glyphs))
    for char in sorted(alphabet):
        canonical,n=check_ipa("got",glyphs[char])
        assert canonical and n>0,(char,glyphs[char])
    @lru_cache(maxsize=None)
    def to_ipa(form):
        raw="".join(glyphs[c] for c in form)
        canonical,n=check_ipa("got",raw)
        assert canonical and n>0,(form,raw)
        return canonical
    # Source is orthography. IPA field is parser metadata only, never a model input.
    # One row per original unsegmented chunk, no known gold labels or word-boundary hints.
    corpus=out/"corpus.tsv"
    with corpus.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(COLUMNS)
        for i,chunk in enumerate(chunks):
            assert 4<=len(chunk)<=100 and chunk.isalpha(), (i,chunk)
            serialized=word("got",chunk,to_ipa(chunk))
            assert Word.from_saved_string(serialized).form==chunk
            w.writerow((i,0,serialized,"","","","",""))
    with corpus.open(encoding="utf-8") as f:
        roundtrip=[Word.from_saved_string(row["lost_token"]).form for row in csv.DictReader(f,delimiter="\t")]
    assert roundtrip==chunks
    print("FIG4B_SOURCE_ROUNDTRIP_PASS",len(roundtrip),sum(map(len,roundtrip)),flush=True)
    report={}
    for lang,target in TARGETS.items():
        original=source/"ipa"/(lang+"-selected.stems")
        assert digest(original)==manifest["lexica"][lang]["sha256"]
        original_lines=original.read_text(encoding="utf-8").splitlines()
        assert len(original_lines)==target
        selected={}
        for line in original_lines:
            parsed=Stem.from_saved_string(line)
            assert parsed.lang==lang and len(parsed.ipa)==1
            ipa,=parsed.ipa
            canonical,n=check_ipa(lang,str(ipa))
            assert canonical==str(ipa) and n>=4
            if n<=10:
                assert canonical not in selected
                selected[canonical]=line
        retained=len(selected)
        with (source/"ipa"/(lang+"-all.tsv")).open(encoding="utf-8") as f:
            pool=list(csv.DictReader(f,delimiter="\t"))
        if lang=="eus":
            pool.sort(key=lambda row:hashlib.sha256(("83017:"+row["ipa"]).encode()).hexdigest())
        for row in pool:
            if len(selected)==target:break
            ipa=row["ipa"]; form=row["stem"]
            if ipa in selected or not 4<=int(row["ipa_length"])<=10:continue
            c,n=check_ipa(lang,ipa)
            assert c==ipa and 4<=n<=10
            selected[ipa]=stem(lang,form,form,0,ipa)
        assert len(selected)==target,(lang,len(selected))
        vocab=out/(lang+".stems")
        vocab.write_text("\n".join(selected.values())+"\n",encoding="utf-8")
        report[lang]=dict(size=target,retained=retained,replaced=target-retained,sha256=digest(vocab),source_sha256=digest(original),ipa_inventory=sorted({str(unit) for x in selected for unit in next(iter(Stem.from_saved_string(selected[x]).ipa)).units}))
    write(out/"manifest.json",dict(kind="independent reconstruction",source_run=SOURCE_RUN,source_artifact=SOURCE_ARTIFACT,source_sha256=digest(raw),corpus_sha256=digest(corpus),chunks=len(chunks),characters=sum(map(len,chunks)),lexica=report,source_input="text",source_ipa_metadata="deterministic broad grapheme rendering only; unused by text-mode model; not a linguistic transcription",segmented=False,known_gold=False,seed=83017,steps=3000,initial_insertion_cost=0.0,final_insertion_cost=3.5,span_length=[4,10],native_vocab_filter=[4,10]))
    print("FIG4B_FROZEN_INPUT_GATE",json.dumps(report,ensure_ascii=False),flush=True)

def train_or_eval(a):
    # dev_misc records the current git HEAD during initiate(). The workflow
    # uses sibling checkouts, so its initial cwd is not a git worktree.
    import subprocess
    a.inputs=a.inputs.resolve()
    a.out=a.out.resolve()
    if a.resume is not None:a.resume=a.resume.resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    print("FIG4B_GIT_CONTEXT_GATE",os.getcwd(),commit,flush=True)
    assert len(commit)==40
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.inputs/"manifest.json").read_text())
    vocab=a.inputs/(a.reference+".stems")
    corpus=a.inputs/"corpus.tsv"
    assert digest(vocab)==manifest["lexica"][a.reference]["sha256"]
    assert digest(corpus)==manifest["corpus_sha256"]
    cfg={"pgm":"FinalPgm","non":"FinalNon","ang":"FinalAng","eus":"FinalContrastBasque","tur":"FinalContrastTurkish"}[a.reference]
    known="ang" if a.reference in ("eus","tur") else a.reference
    sys.argv[1:]=["--cfg",cfg,"--data_path",str(corpus.resolve()),"--vocab_path",str(vocab.resolve()),
        "--log_dir",str((a.out/"model").resolve()),"--lost_lang","got","--known_lang",known,
        "--input_format","text","--span_candidates","all","--char_per_batch","400","--accum_gradients","1",
        "--eval_interval","100","--check_interval","100","--no_save_alignment","--bij_reg_hyper","100",
        "--random_seed",str(a.seed),"--init_ins_del_cost",str(a.initial_cost),"--min_ins_del_cost","3.5","--num_anneal_steps","2000"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors();register_tensor_cls(LogTensor);parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);set_random_seeds(g.random_seed)
    assert not (g.segmented or g.use_full_oracle or g.use_vc_oracle)
    assert g.known_lang==known and bool(g.use_oracle)==(a.reference in ("eus","tur"))
    assert g.init_ins_del_cost==a.initial_cost and g.min_ins_del_cost==3.5
    assert g.random_seed==a.seed
    assert g.input_format=="text" and g.span_candidates=="all" and g.num_steps==3000
    assert g.min_word_length==4 and g.max_word_length==10 and g.use_stem and g.num_anneal_steps==2000
    assert g.optim_cls=="sgd" and g.learning_rate==0.2
    # The unlabelled corpus has no known words. Seed its orthographic charset
    # with the reference lexicon, without injecting any token-level correspondences.
    forms=[Stem.from_saved_string(x).full_form for x in vocab.read_text(encoding="utf-8").splitlines()]
    CharSetFactory().get_char_set(forms,known,False)
    manager=ExtractManager();trainer=manager.trainer
    if g.use_oracle: assert len(manager.model.align_units)>0
    print("ORIGINAL_CONFIG_GATE",cfg,known,g.use_oracle,g.align_mode,a.seed,a.initial_cost, len(manager.model.align_units) if g.use_oracle else 0,flush=True)
    loader=manager.dl_reg[trainer.tracker.tasks[0]]
    sampler=ResumableSampler(loader);sampler.validate()
    assert len(manager.model.vocab)==TARGETS[a.reference],(a.reference,len(manager.model.vocab))
    assert len(loader.dataset)==manifest["chunks"]
    assert sum(loader.batch_sampler.lengths)==manifest["characters"]
    key=dict(reference=a.reference,seed=a.seed,initial_cost=a.initial_cost,cfg=cfg,known_lang=known,oracle=bool(g.use_oracle),manifest_sha=digest(a.inputs/"manifest.json"),vocab_sha=digest(vocab),corpus_sha=digest(corpus))
    print("FIG4B_DECODER_GATE",json.dumps(key),len(manager.model.vocab),flush=True)
    def load_state():
        assert a.resume and a.resume.is_file()
        state=torch.load(a.resume,map_location="cpu")
        assert state["key"]==key and state["step"]==a.start
        trainer.model.load_state_dict(state["model"],strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        for k,v in state["schedule"].items():setattr(trainer,k,v)
        for k,v in state["counters"].items():trainer.tracker[k]._pbar.count=v
        sampler.pending=state["pending"]
        sampler.batch_digest=bytes.fromhex(state["batch_digest"])
        manager.evaluator.dl.batch_sampler.idx_batches=state["eval_batches"]
        restore_rng(state["rng"])
        assert trainer.global_step==a.start
        print("FIG4B_RESUME_GATE",a.reference,a.start,flush=True)
    def save():
        payload=dict(key=key,step=trainer.global_step,model=trainer.model.state_dict(),optimizer=trainer.optimizer.state_dict(),
                     schedule={k:getattr(trainer,k) for k in SCHEDULE},counters={k:trainer.tracker[k].value for k in COUNTERS},
                     pending=sampler.pending,batch_digest=sampler.batch_digest.hex(),rng=rng_state(),eval_batches=manager.evaluator.dl.batch_sampler.idx_batches)
        atomicsave(a.out/"checkpoint.pt",payload)
        write(a.out/"status.json",dict(**key,step=trainer.global_step,batch_digest=sampler.batch_digest.hex()))
    def evaluate():
        # Use the original model's cutoff-aware segmentation, not Top-K accuracy.
        # Reuse the expensive alignment tensor across all confidence thresholds.
        assert g.inference_mode=="old";model=manager.model;model.eval()
        set_argument("cut_off",[-math.log(t) for t in THRESHOLDS],_force=True)
        counts={str(t):0 for t in THRESHOLDS};den=0;seen=0
        with torch.no_grad(), (a.out/"decoded-spans.jsonl").open("w",encoding="utf-8") as f:
            for bi,batch in enumerate(manager.evaluator.dl):
                if bi%a.shards!=a.shard:continue
                manager.evaluator.cut_off=math.log(THRESHOLDS[0])
                ret=model(batch)
                den+=int(batch.lengths.sum().item());seen+=batch.batch_size
                for t in THRESHOLDS:
                    manager.evaluator.cut_off=math.log(t)
                    decoded=model._prepare_return(batch,ret.extracted,ret.costs,ret.emb_repr)
                    records=manager.evaluator._get_annotations_for_batch(decoded,batch)
                    for ri,record in enumerate(records):
                        covered=set()
                        for match in record.top_matched:
                            span,=match.hypothesis.segments[0].single_segments
                            confidence=math.exp(match.raw_avg_char_log_prob)
                            assert math.isfinite(confidence)
                            if confidence+1e-7<t:continue
                            covered.update(range(span.start,span.end+1))
                            f.write(json.dumps(dict(batch=bi,row=ri,threshold=t,start=int(span.start),end=int(span.end),confidence=confidence),ensure_ascii=False)+"\n")
                        assert len(covered)<=len(record.pred)
                        counts[str(t)]+=len(covered)
                if bi%25==a.shard:print("FIG4B_EVAL_PROGRESS",a.reference,a.shard,bi,den,flush=True)
        assert den>0 and all(0<=x<=den for x in counts.values())
        write(a.out/"curve.json",dict(**key,step=3000,shard=a.shard,shards=a.shards,characters=den,chunks=seen,covered=counts,coverage={k:v/den for k,v in counts.items()},method="native threshold-specific decode; exp(raw_ll/lost span length); union of covered characters"))
        print("FIG4B_EVAL_COMPLETE",a.reference,a.shard,den,counts,flush=True)
    def run(dl_reg):
        if a.start:load_state()
        else:
            assert trainer.global_step==0 and a.resume is None
            torch.empty((),dtype=torch.int64).random_()
        if a.mode=="preflight":
            trainer.model.eval()
            with torch.no_grad():
                ret=trainer.model(sampler.next_batch())
                scores=ret.extracted.matches.raw_ll.rename(None)
                assert torch.isfinite(scores).all() and (scores>-9999).any()
            # Disposable smoke update; production starts fresh at step zero.
            m=trainer.train_one_step(loader);trainer.update(trainer.main_tname)
            values={k:float(getattr(m,k).mean) for k in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg")}
            assert trainer.global_step==1 and all(math.isfinite(v) for v in values.values()),values
            print("FIG4B_SMOKE_GATE_PASS",a.reference,json.dumps(values),flush=True)
            return
        if a.mode=="eval":
            assert a.start==3000
            evaluate();return
        assert a.start<a.stop<=3000 and a.stop-a.start<=500
        while trainer.global_step<a.stop:
            task=trainer.tracker.draw_task()
            assert dl_reg[task] is loader
            m=trainer.train_one_step(loader);trainer.update(trainer.main_tname)
            step=trainer.global_step
            values={k:float(getattr(m,k).mean) for k in ("total_loss","grad_norm","posterior_spans","avg_log_probs","bij_reg")}
            assert all(math.isfinite(v) for v in values.values()),(step,values)
            if step==1 or step%10==0:
                print("FIG4B_PROGRESS",a.reference,step,json.dumps(values),flush=True)
            if step%25==0 or step==a.stop:save()
        assert trainer.global_step==a.stop
        print("FIG4B_STAGE_COMPLETE",a.reference,a.stop,flush=True)
    with patch.object(trainer,"train",run),patch.object(loader,"get_next_batch",sampler.next_batch):
        manager.run()
    trainer.metric_writer.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["prepare","preflight","train","eval"],required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",choices=TARGETS)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--initial-cost",type=int,choices=[0,10],required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=0)
    p.add_argument("--resume",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=2)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.source,a.out)
    else:train_or_eval(a)
