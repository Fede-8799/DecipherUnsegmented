"""One blind frozen Skeireins A/B transfer; only unlabeled Biblical text fits B."""
import argparse,collections,csv,hashlib,json,math
from pathlib import Path
import torch
from gothic_skeireins_predict import begin,unchanged
from gothic_frozen_global_diagnostics import top_pairs,K
from gothic_background_core import ALPHA,contexts,recover_book_chunks,viterbi_exact_count,score_path,selftest

class ExternalSkipPrior:
    def __init__(self,surfaces,alphabet,forbidden):
        self.alphabet=frozenset(alphabet)
        self.counts=collections.Counter()
        assert ALPHA==0.5 and self.alphabet
        assert forbidden.isdisjoint(surfaces), "Skeireins source surface overlaps the Biblical fit"
        self.totals=collections.Counter()
        for surface in surfaces:
            assert set(surface)<=self.alphabet
            for ctx,c in contexts(surface):
                self.counts[ctx,c]+=1
                self.totals[ctx]+=1
        self.n=sum(self.counts.values())
        assert self.n>0
        self.z=sum(count*self.logp(ctx,c) for (ctx,c),count in self.counts.items())/self.n
    def logp(self,ctx,c):
        return math.log((self.counts[ctx,c]+ALPHA)/(self.totals[ctx]+ALPHA*len(self.alphabet)))
    def offsets(self,surface):
        return [self.logp(ctx,c)-self.z for ctx,c in contexts(surface)]
    def summary(self):
        return {"alpha":ALPHA,"training_characters":self.n,"mean_logp":self.z,
            "source":"all historical primary Biblical model chunks; no Skeireins observations in estimation",
            "objective":"Original B span scores and exact native cardinality; centered trigram correction on skipped characters"}

def transfer(a):
    selftest()
    assert math.isclose(ExternalSkipPrior(["aa"],"ab",{"bb"}).z,-math.log(4/3))
    a.mode="blind"
    from xib.aligned_corpus.corpus import AlignedCorpus
    from xib.aligned_corpus.dataset import AlignedDataset
    from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
    from xib.batch import BatchSampler
    from gothic_skeireins_predict import g
    info=json.loads((a.tmp/"manifest.json").read_text())
    assert info["orthographic_and_IPA_overlap_checked"] and info["blank_labels_and_one_pseudotoken_per_chunk"]
    assert len(info["blind_chunks"])==44 and len({x["leaf"] for x in info["blind_chunks"]})==7
    train=a.tmp/"biblical_blind.tsv"; test=a.tmp/"skeireins_blind.tsv"
    def verify_rows(path):
        surface=[]; ipas=[]
        with path.open(encoding="utf8",newline="") as f:
            for i,r in enumerate(csv.DictReader(f,delimiter="\t")):
                assert r["sentence_idx"]==str(i) and r["word_idx"]=="0"
                assert all(v=="" for k,v in r.items() if k not in {"sentence_idx","word_idx","lost_token"})
                lang,text,ipa=r["lost_token"].split(";")
                assert lang=="got" and ipa.startswith("{") and ipa.endswith("}")
                surface.append(text);ipas.append(ipa)
        return surface,ipas
    raw_train,ipa_train=verify_rows(train)
    raw_test,ipa_test=verify_rows(test)
    assert not set(raw_train).intersection(raw_test) and not set(ipa_train).intersection(ipa_test)
    assert hashlib.sha256(a.corpus.read_bytes()).hexdigest()=="8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
    # Independently recover the exact accepted orthography from pinned Wulfila primary Bible;
    # verifies the original corpus and its contribution to the background without reading gold columns.
    _,chunks=recover_book_chunks(a.wulfila,a.corpus)
    assert ["".join(parts) for parts,_ in chunks]==raw_train
    assert hashlib.sha256(a.vocab.read_bytes()).hexdigest()=="cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"
    manager,state=begin(a,train)
    ev=manager.evaluator; model=manager.model
    ds=AlignedDataset(AlignedCorpus.from_tsv("got","pgm",str(test)))
    assert len(ds.data)==len(info["blind_chunks"])
    charset={c for c in ev.dl.dataset.corpus.char_sets["got"].unit2id if isinstance(c,str) and len(c)==1}
    prior=ExternalSkipPrior(raw_train,charset,set(raw_test))
    vals=ev.vocab
    lengths=torch.tensor([len(v) for v in vals],dtype=torch.float32)
    minimum=g.min_word_length
    skip0=math.log(model.p_unmatched)+float(model.span_bias(False))
    biases={k:float(v) for k,v in model.span_bias(True).items()}
    supported=[]
    for i,sent in enumerate(ds.data):
        txt=str(sent.to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=False).content)
        assert txt==raw_test[i] and not set(txt)-charset
        assert hashlib.sha256(txt.encode()).hexdigest()==info["blind_chunks"][i]["text_sha256"]
        supported.append(i)
    sampler=BatchSampler([str(ds.data[i]) for i in supported],[ds.data[i].length for i in supported],shuffle=False,training=False)
    out={}; emitted={arm:{k:0 for k in K} for arm in ("A","B")}; changes=0
    for group in sampler.idx_batches:
        idx=[supported[int(x)] for x in group]
        with torch.no_grad():
            batch=collate_aligned_dataset_items([ds[x] for x in idx]).cuda()
            ret=model(batch); records=ev._get_annotations_for_batch(ret,batch)
            raw=ret.extracted.matches.raw_ll.rename(None).cpu()
            ll=ret.extracted.matches.ll.rename(None).cpu()
            viable=ret.extracted.viable_spans.viable.rename(None).cpu()
            assert raw.ndim==4 and ll.shape==raw.shape and viable.shape==raw.shape[:3]
            best=ll.max(dim=-1).values
            has10=(torch.isfinite(raw)&(raw>-9999.0)).sum(dim=-1)>=10
            for j,(i,record) in enumerate(zip(idx,records)):
                assert not record.gold.segments and i not in out
                entry={}
                native=[]
                for prediction in record.pred.segments:
                    span,=prediction.single_segments
                    native.append((int(span.start),int(span.end)))
                path=tuple(sorted(native))
                assert len({s for s,e in path})==len(path) and all(e<t for (s,e),(t,u) in zip(path,path[1:]))
                n=int(batch.lengths[j].item())
                assert n==len(raw_test[i])
                scores={}
                for s,eidx in viable[j].nonzero().tolist():
                    length=eidx+minimum; end=s+length-1; value=float(best[j,s,eidx])
                    if end<n and math.isfinite(value) and value>-9999.0:
                        scores[s,end]=value+biases[length]
                assert all(p in scores for p in path)
                uniform=[skip0]*n
                optimum,_=viterbi_exact_count(uniform,scores,len(path))
                assert optimum-score_path(uniform,scores,path)<=0.002, "Native path is not uniform optimum"
                proposed=path
                eligible={p:v for p,v in scores.items() if has10[j,p[0],p[1]-p[0]+1-minimum]}
                if path and all(p in eligible for p in path):
                    variant=[skip0+v for v in prior.offsets(raw_test[i])]
                    optimum,candidate=viterbi_exact_count(variant,eligible,len(path))
                    if optimum-score_path(variant,eligible,path)>1e-5:
                        proposed=candidate
                assert len(proposed)==len(path) and all(e<t for (s,e),(t,u) in zip(proposed,proposed[1:]))
                changes+=int(proposed!=path)
                chunk_budgets={}
                for arm,p in (("A",native),("B",proposed)):
                    rank=[]
                    for s,e in p:
                        pairs,_=top_pairs(raw[j],lengths,minimum,s,[e-s+1-minimum],False)
                        rank.append({"anchor":s,"pairs":pairs})
                    counts={k:sum(min(k,len(x["pairs"])) for x in rank) for k in K}
                    for k in K: emitted[arm][k]+=counts[k]
                    entry[arm]=rank;chunk_budgets[arm]=counts
                assert chunk_budgets["A"]==chunk_budgets["B"],"per-chunk candidate budgets differ"
                out[i]=entry
    assert len(out)==44 and emitted["A"]==emitted["B"]=={1:440,5:2200,10:4400}
    unchanged(manager,state)
    assert a.out.is_dir()
    report={"scope":"prospective blind unscored A/B; restricted transfer with the same 633 Biblical-development candidates",
        "checkpoint_step":2600,"no_model_selection":True,"results_are_rankings_not_scores":True,
        "controls":{"orthographic_and_IPA_text_verified":True,"equal_candidates_per_chunk_and_k":True},
        "external_background":prior.summary(),"changed_chunks":changes,"emitted_candidates":emitted,
        "candidate_stems":list(map(str,vals)),"blind_rankings":out}
    (a.out/"blind_rankings_AB.json").write_text(json.dumps(report,sort_keys=True)+"\n")
    (a.out/"blind_manifest.json").write_text(json.dumps(info,sort_keys=True)+"\n")
    print("SKEIREINS_AB_BLIND_READY",json.dumps({"chunks":len(out),"changed_chunks":changes,"emitted":emitted,"scored":False}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("tmp","corpus","vocab","weights","status","out","wulfila"):p.add_argument(k,type=Path)
    transfer(p.parse_args())
