"""Frozen, blind Gothic holdout audit; no learning or gold in inference job."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

FIELDS = ("sentence_idx","word_idx","lost_token","lost_lemma","known_tokens","known_lemmas","lost_stems","known_stems")
PIN = "bd18a31ac53d7c3b5bb25d43fb3280fa92e01ba3"

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1024*1024), b""):
            h.update(c)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def write(p,x):
    p.write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2)+"\n",encoding="utf8")

def rows(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def ids(rs):
    return sorted({int(r["sentence_idx"]) for r in rs})

def initialize(tsv,vocab,out):
    import torch
    from dev_misc.arglib import g, parse_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from dev_misc.trainlib import set_random_seeds
    from xib.cfg import reg
    from xib.model.log_tensor import LogTensor
    # Import the complete native manager before parsing FinalPgm: its imports
    # register feat_groups and the remaining model/trainer/evaluator arguments.
    from xib.training.manager import ExtractManager  # noqa: F401
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(tsv),"--vocab_path",str(vocab),
        "--log_dir",str(out),"--char_per_batch","100","--accum_gradients","4",
        "--eval_interval","100","--check_interval","100","--no_save_alignment","--bij_reg_hyper","10"]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    assert g.input_format=="text" and g.use_stem and not (g.segmented or g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    assert g.min_word_length==4 and g.max_word_length==10
    return g

def prepare(sample,vocab,out):
    from xib.aligned_corpus.corpus import AlignedCorpus
    m=read(sample/"manifest.json")
    assert sha(sample/"train_10pct.tsv")==m["train_sha256"]
    assert sha(sample/"heldout_90pct.tsv")==m["heldout_sha256"]
    assert sha(vocab)==m["vocabulary_sha256"]
    blind=out/"blind"; gold=out/"gold"
    blind.mkdir(parents=True);gold.mkdir()
    initialize(sample/"train_10pct.tsv",vocab,out/"prep-log")
    shutil.copyfile(vocab,blind/"pgm.stems")
    write(blind/"original-manifest.json",m)
    seen=set()
    for split,filename in (("train","train_10pct.tsv"),("holdout","heldout_90pct.tsv")):
        path=sample/filename
        rs=rows(path);keys=ids(rs)
        assert not seen.intersection(keys)
        seen.update(keys)
        corpus=AlignedCorpus.from_tsv("got","pgm",str(path))
        assert len(corpus)==len(keys)
        labels={}
        with (blind/(split+".tsv")).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS,delimiter="\t",lineterminator="\n")
            writer.writeheader()
            for r in rs:
                writer.writerow({k:r[k] if k in FIELDS[:3] else "" for k in FIELDS})
        for idx,sentence in zip(keys,corpus.sentences):
            us=sentence.to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=True)
            labels[str(idx)]={"text":str(us.content),"items":[
                {"spans":[[int(s.start),int(s.end)] for s in seg.single_segments],
                 "targets":sorted(map(str,seg.aligned_contents))} for seg in us.segments]}
        write(gold/(split+".json"),labels)
    assert len(seen)==m["total_sentences"]
    write(blind/"hashes.json",{p.name:sha(p) for p in blind.iterdir()})
    write(gold/"hashes.json",{p.name:sha(p) for p in gold.iterdir()})

def predict(blind,checkpoint,out):
    import torch
    from xib.aligned_corpus.char_set import CharSetFactory
    from xib.aligned_corpus.corpus import AlignedCorpus
    from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
    from xib.aligned_corpus.dataset import AlignedDataset
    from xib.batch import BatchSampler
    from xib.training.manager import ExtractManager
    assert not (blind.parent/"gold").exists()
    for name,d in read(blind/"hashes.json").items():
        assert sha(blind/name)==d
    for split in ("train","holdout"):
        assert all(not any(r[k] for k in FIELDS[3:]) for r in rows(blind/(split+".tsv")))
    original=read(blind/"original-manifest.json")
    g=initialize(blind/"train.tsv",blind/"pgm.stems",out/"model-log")
    # AlignedCorpus requires a nonempty known-side TEXT charset although
    # the model uses the separate known IPA charset from the unpaired vocab.
    CharSetFactory().get_char_set(["a"],"pgm",False)
    manager=ExtractManager()
    state=torch.load(checkpoint,map_location="cpu")
    digest=sha(checkpoint)
    assert state["step"]==2900 and state["phase"]=="post_step"
    assert state["manifest"]==original and state["threads"]==4
    assert state["summary"]["configuration"]["bij_reg_hyper"]==10
    ignore={"data_path","vocab_path","log_dir"}
    config=json.loads(json.dumps(g.as_dict(),default=str))
    assert {k:v for k,v in config.items() if k not in ignore}=={k:v for k,v in state["summary"]["configuration"].items() if k not in ignore}
    manager.model.load_state_dict(state["model"],strict=True)
    for k,v in state["schedule"].items():
        setattr(manager.trainer,k,v)
    manager.model.eval()
    assert len(manager.model.vocab)==633
    train=manager.evaluator.dl.dataset
    alphabet=set(train.corpus.char_sets["got"].unit2id)
    vocab=list(map(str,manager.evaluator.vocab))
    assert len(set(vocab))==len(vocab)
    model_before={k:v.detach().clone() for k,v in manager.model.state_dict().items()}
    result={}
    for split in ("train","holdout"):
        keys=ids(rows(blind/(split+".tsv")))
        ds=train if split=="train" else AlignedDataset(AlignedCorpus.from_tsv("got","pgm",str(blind/"holdout.tsv")))
        assert len(ds.data)==len(keys)
        pred={}
        supported=[]
        for i,(idx,sent) in enumerate(zip(keys,ds.data)):
            raw=sent.to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=False)
            text=str(raw.content)
            unknown=sorted(set(text)-alphabet)
            pred[str(idx)]={"text":text,"unknown":unknown,"spans":[]}
            if not unknown:
                supported.append(i)
        if split=="train":
            assert len(supported)==len(keys)
            batches=state["eval_batches"]
        else:
            lengths=[ds.data[i].length for i in supported]
            sampler=BatchSampler([str(ds.data[i]) for i in supported],lengths,shuffle=False,training=False)
            batches=[[supported[int(j)] for j in group] for group in sampler.idx_batches]
        visited=set()
        with torch.no_grad():
            for no,group in enumerate(batches,1):
                ii=[int(i) for i in group]
                assert not visited.intersection(ii)
                visited.update(ii)
                batch=collate_aligned_dataset_items([ds[i] for i in ii]).cuda()
                ret=manager.model(batch)
                records=manager.evaluator._get_annotations_for_batch(ret,batch)
                assert len(records)==len(ii)
                for j,(i,record) in enumerate(zip(ii,records)):
                    assert not record.gold.segments
                    for item in record.pred.segments:
                        span,=item.single_segments
                        start,end=int(span.start),int(span.end)
                        scores=ret.extracted.matches.raw_ll[j,start,end-start+1-g.min_word_length].rename(None)
                        order=torch.argsort(scores,descending=True,stable=True)[:10]
                        ranks=[vocab[n] for n in order.tolist() if scores[n]>-9999.0]
                        pred[str(keys[i])]["spans"].append({"start":start,"end":end,"ranks":ranks})
                if no%100==0: print("PREDICT",split,no,len(visited),flush=True)
        assert visited==set(supported)
        result[split]=pred
    assert sha(checkpoint)==digest
    assert all(torch.equal(v.rename(None),manager.model.state_dict()[k].rename(None)) for k,v in model_before.items())
    write(out/"rankings.json",{"checkpoint_sha256":digest,"checkpoint_commit":PIN,"step":2900,
        "candidate_vocabulary":vocab,"predictions":result,"blind_hashes":read(blind/"hashes.json")})
    manager.trainer.metric_writer.close()

def score(gold,rankings,out):
    for name,d in read(gold/"hashes.json").items():
        assert sha(gold/name)==d
    r=read(rankings)
    assert r["step"]==2900 and r["checkpoint_commit"]==PIN
    vocab=set(r["candidate_vocabulary"])
    assert len(vocab)==633
    train=read(gold/"train.json")
    train_text=[x["text"] for x in train.values()]
    def stat():
        return dict(n=0,attempted=0,hits={str(k):0 for k in (1,5,10)},rr=0.0)
    def add(s,rank,attempted):
        s["n"]+=1;s["attempted"]+=int(attempted)
        if rank is not None:
            s["rr"]+=1/rank
            for k in s["hits"]: s["hits"][k]+=int(rank<=int(k))
    def finish(s):
        n=s["n"]
        return dict(n=n,hits=s["hits"],accuracy={k:v/n if n else None for k,v in s["hits"].items()},
            coverage=s["attempted"]/n if n else None,MRR_at_10=s["rr"]/n if n else None)
    output={}
    for split in ("train","holdout"):
        g=read(gold/(split+".json"))
        p=r["predictions"][split]
        assert set(g)==set(p)
        stats={"all":stat(),"source_stem_unseen":stat(),"source_stem_seen":stat()}
        unknown_segments=0;total_pred=0
        for idx,entry in g.items():
            pred=p[idx]
            assert entry["text"]==pred["text"]
            unknown_segments+=bool(pred["unknown"])
            assert not pred["unknown"] or not pred["spans"]
            starts={}
            for span in pred["spans"]:
                a,b=span["start"],span["end"]
                ranks=span["ranks"]
                assert 0<=a<=b<len(entry["text"]) and a not in starts and 4<=b-a+1<=10
                assert len(ranks)<=10 and len(set(ranks))==len(ranks) and set(ranks)<=vocab
                starts[a]=(b,ranks);total_pred+=1
            for item in entry["items"]:
                targets=set(item["targets"])
                eligible=[(a,b) for a,b in item["spans"] if a in starts and starts[a][0]<=b]
                rr=[i for a,b in eligible for i,y in enumerate(starts[a][1],1) if y in targets]
                rank=min(rr) if rr else None
                attempted=any(starts[a][1] for a,b in eligible)
                add(stats["all"],rank,attempted)
                if split=="holdout":
                    unseen=all(not any(entry["text"][a:b+1] in t for t in train_text) for a,b in item["spans"])
                    add(stats["source_stem_unseen" if unseen else "source_stem_seen"],rank,attempted)
        output[split]={k:finish(v) for k,v in stats.items() if k=="all" or split=="holdout"}
        output[split].update(segments=len(g),unknown_segments=unknown_segments,predicted_spans=total_pred)
    # Exact historical transductive prefix-metric parity is a mandatory gate.
    assert output["train"]["all"]["n"]==645 and output["train"]["all"]["hits"]=={"1":222,"5":263,"10":274},output["train"]
    output.update(checkpoint_commit=PIN,checkpoint_sha256=r["checkpoint_sha256"],
        predictions_sha256=sha(rankings),scope="sentence-heldout; closed-set reference vocabulary; source-stem novelty separately reported")
    write(out,output)
    print(json.dumps(output,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","predict","score"))
    parser.add_argument("paths",nargs=3,type=lambda p:Path(p).resolve())
    a=parser.parse_args()
    {"prepare":prepare,"predict":predict,"score":score}[a.mode](*a.paths)
