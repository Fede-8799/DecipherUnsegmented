"""Run matched frozen Old-Viterbi boundary control vs cross-book character background."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch
import torch
from gothic_skeireins_predict import begin, unchanged
from gothic_frozen_global_diagnostics import K, top_pairs, rank_for, encode_evidence
from gothic_background_core import recover_book_chunks, SkipPrior, viterbi_exact_count, score_path, selftest

PINS={"corpus":"8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298",
      "vocab":"cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"}
A_EXPECTED={"prefix":(2317,2863,2896),"exact":(2098,2531,2559)}
G_EXPECTED={"prefix":(2194,2797,3210),"exact":(1943,2554,2990)}
N=7066

def main(a):
    selftest()
    for f,sha in PINS.items():
        assert hashlib.sha256(getattr(a,f).read_bytes()).hexdigest()==sha, f
    surface_books,chunks=recover_book_chunks(a.wulfila,a.corpus)
    a.mode="background"
    a.tmp.mkdir(parents=True,exist_ok=False)
    a.out.mkdir(parents=True,exist_ok=True)
    m,state=begin(a,a.corpus)
    from gothic_skeireins_predict import g
    ev,model=m.evaluator,m.model
    assert not (model.training or g.save_model_ret or g.use_oracle)
    assert g.inference_mode=="old" and g.input_format=="text"
    assert len(ev.dl.dataset)==len(chunks)
    vocab=ev.vocab
    ids={stem:i for i,stem in enumerate(vocab)}
    lens=torch.tensor([len(v) for v in vocab],dtype=torch.float32)
    assert len(ids)==633
    minimum=g.min_word_length
    skip0=math.log(model.p_unmatched)+float(model.span_bias(False))
    biases={k:float(v) for k,v in model.span_bias(True).items()}
    units=ev.dl.dataset.corpus.char_sets["got"].unit2id
    alphabet={c for c in units if isinstance(c,str) and len(c)==1}
    assert all(set(s)<=alphabet for s in surface_books)
    prior=SkipPrior(chunks,surface_books,alphabet)
    stats=collections.Counter(); total=collections.Counter()
    metric=collections.defaultdict(collections.Counter)
    fold=collections.defaultdict(collections.Counter)
    transitions=collections.defaultdict(collections.Counter)
    rows=[]
    orig=ev._get_annotations_for_batch

    def observe(ret,batch):
        recs=orig(ret,batch)
        raw=ret.extracted.matches.raw_ll.rename(None).cpu()
        ll=ret.extracted.matches.ll.rename(None).cpu()
        viable=ret.extracted.viable_spans.viable.rename(None).cpu()
        assert raw.ndim==4 and ll.shape==raw.shape and viable.shape==raw.shape[:3]
        best=ll.max(dim=-1).values
        has10=(torch.isfinite(raw)&(raw>-9999.0)).sum(dim=-1)>=10
        for i,(record,sentence) in enumerate(zip(recs,batch.sentences)):
            surface=str(sentence.to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=False).content)
            n=int(batch.lengths[i].item())
            assert len(surface)==n and surface in surface_books
            key,offset=prior.offsets(surface)
            family=key or "ambiguous_unchanged"
            stats["sentences"]+=1
            fold[family]["sentences"]+=1
            decoded={}
            for p in record.pred.segments:
                span,=p.single_segments
                start,end=int(span.start),int(span.end)
                assert start not in decoded
                decoded[start]=end
            path=tuple(sorted(decoded.items()))
            assert all(q[1]<r[0] for q,r in zip(path,path[1:]))
            scores={}
            for s,eidx in viable[i].nonzero().tolist():
                length=eidx+minimum
                end=s+length-1
                value=float(best[i,s,eidx])
                if end<n and math.isfinite(value) and value>-9999.0:
                    scores[s,end]=value+biases[length]
            assert all(p in scores for p in path)
            control=[skip0]*n
            reference_score=score_path(control,scores,path)
            uniform_score,_=viterbi_exact_count(control,scores,len(path))
            residual=uniform_score-reference_score
            stats["largest_native_optimality_residual"]=max(stats["largest_native_optimality_residual"],residual)
            if residual>0.002:
                stats["native_path_suboptimal_under_uniform"]+=1
            proposed=path
            if offset is not None and path:
                # Preserve the effective budget, not merely the number of anchors.
                eligible={p:w for p,w in scores.items() if has10[i,p[0],p[1]-p[0]+1-minimum]}
                if all(p in eligible for p in path):
                    variant=[skip0+v for v in offset]
                    optimum,bg=viterbi_exact_count(variant,eligible,len(path))
                    if optimum-score_path(variant,eligible,path)>1e-5:
                        proposed=bg
                else:
                    stats["short_native_list_unchanged"]+=1
            stats["changed_sentences"]+=int(proposed!=path)
            fold[family]["changed_sentences"]+=int(proposed!=path)
            fold[family]["changed_anchor_count"]+=len(set(path)-set(proposed))
            for arm,p in (("A",path),("B",proposed)):
                total[arm+"_covered_chars"]+=sum(e-s+1 for s,e in p)
            def fixed(p):
                return {s:top_pairs(raw[i],lens,minimum,s,[e-s+1-minimum],False) for s,e in p}
            A=fixed(path)
            B=A if proposed==path else fixed(proposed)
            G={s:top_pairs(raw[i],lens,minimum,s,[ix for ix in range(raw.shape[2])
                     if s+ix+minimum<=n and viable[i,s,ix]],False) for s,_ in path}
            pools={"A":A,"G":G,"B":B}
            for k in K:
                budgets={arm:sum(min(k,len(x[0])) for x in pool.values()) for arm,pool in pools.items()}
                assert budgets["A"]==budgets["B"],"per-sentence budget differs"
                for arm,v in budgets.items():
                    total[f"{arm}_pairs_at_{k}"]+=v
            # Gold appears only here, after both paths and lexical lists are frozen.
            for j,gold in enumerate(record.gold.segments):
                spans=[(s.start,s.end) for s in gold.single_segments]
                good={ids[v] for v in gold.aligned_contents if v in ids}
                fold[family]["gold"]+=1
                ranks={kind:{arm:rank_for(pool,spans,good,exact=(kind=="exact"))
                             for arm,pool in pools.items()} for kind in ("prefix","exact")}
                rows.append({"sentence":int(stats["sentences"])-1,"occurrence":j,"fold":family,"ranks":ranks})
                for kind,x in ranks.items():
                    for k in K:
                        hits={arm:0<v<=k for arm,v in x.items()}
                        for arm,hit in hits.items():
                            metric[kind,arm][k]+=hit
                            fold[family][f"{kind}_{arm}_{k}"]+=hit
                        transitions[kind,k][f"{int(hits['A'])}->{int(hits['B'])}"]+=1
        return recs

    with torch.no_grad(),patch.object(ev,"_get_annotations_for_batch",observe):
        ev.evaluate("0_2600")
    unchanged(m,state)
    observed={arm:{kind:tuple(metric[kind,arm][k] for k in K)
                   for kind in ("prefix","exact")} for arm in ("A","G","B")}
    gate=(len(rows)==N and stats["sentences"]==3879 and observed["A"]==A_EXPECTED
          and observed["G"]==G_EXPECTED and stats["native_path_suboptimal_under_uniform"]==0
          and all(total[f"A_pairs_at_{k}"]==total[f"B_pairs_at_{k}"] for k in K))
    summary={"gate_pass":gate,"checkpoint":2600,"all_gold":len(rows),"metrics":observed if gate else {"A":observed["A"],"G":observed["G"]},
             "transitions_A_B":{f"{kind}_{k}":dict(v) for (kind,k),v in transitions.items()} if gate else {},
             "stats":dict(stats),"budgets_and_coverage":dict(total),"book_fit":prior.stats,
             "folds":{k:dict(v) for k,v in fold.items()} if gate else {},
             "objective":"old Viterbi with original span log scores; centered alpha=0.5 orthographic trigram only on skips; exact native span count and emitted pairs in every sentence",
             "interpretation":"Transductive Biblical Gothic development experiment; language background trained leaving the whole test book and exact duplicate surfaces out. Frozen checkpoint trained on entire Biblical corpus."}
    (a.out/"summary.json").write_text(encode_evidence(summary,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    if gate:
        (a.out/"occurrences.jsonl").write_text("".join(encode_evidence(x)+"\n" for x in rows),encoding="utf-8")
    print("GOTHIC_BACKGROUND_SUMMARY",encode_evidence(summary),flush=True)
    if not gate:
        raise SystemExit("Native/reference/DP/budget gate failed; do not interpret variant")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("corpus","vocab","weights","status","wulfila","tmp","out"):
        p.add_argument(opt,type=lambda s:Path(s).resolve())
    main(p.parse_args())
