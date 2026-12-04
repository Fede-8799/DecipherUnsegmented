"""Run matched frozen Old-Viterbi boundary control vs cross-book character background."""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from gothic_frozen_robustness import (K, top_pairs, rank_for, encode_evidence, CHECKPOINTS,
    PROFILES, load_pilot_inputs, initiate, reg, patch_named_tensors, register_tensor_cls,
    LogTensor, parse_args, show_args, set_random_seeds, g, ExtractManager, read_checkpoint, restore_rng)
from gothic_background_core import recover_book_chunks, SkipPrior, viterbi_exact_count, score_path, selftest

PINS={"corpus":"8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298",
      "vocab":"cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"}
EXPECTED_A=(2665,2931,3029)
EXPECTED_C=(2861,3644,4193)
N=7066

def sentence_ci(rows):
    # Paired within the exact same occurrences; sentence clusters, fixed seed.
    denom=np.zeros(3879,dtype=np.int64)
    d=np.zeros((3879,len(K)),dtype=np.int64)
    for row in rows:
        n=row["sentence"];denom[n]+=1
        x=row["ranks"]["exact"]
        for j,k in enumerate(K):
            d[n,j]+=int(0<x["B"]<=k)-int(0<x["A"]<=k)
    rng=np.random.default_rng(20261203)
    sims=[]
    for start in range(0,1999,32):
        ix=rng.integers(len(d),size=(min(32,1999-start),len(d)))
        ds=denom[ix].sum(axis=1)
        sims.extend(100*d[ix].sum(axis=1)/ds[:,None])
    q=np.quantile(sims,[0.025,0.975],axis=0)
    return {str(k):{"delta_pp":100*int(d[:,j].sum())/int(denom.sum()),
            "sentence_cluster_95_pp":[float(q[0,j]),float(q[1,j])]} for j,k in enumerate(K)}


def main(args):
    selftest()
    run, job = 47305978841, 145050652922
    commit = "087cdfad816d3425245824fcd93e6692d51b6440"
    batch_chars, accum_gradients, profile_variant = PROFILES["400x1"]
    corpus,manifest=load_pilot_inputs(args)
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    args.out.mkdir(parents=True,exist_ok=True)
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),
        "--vocab_path",str(args.vocab),"--log_dir",str(args.out / "native-logs"),
        "--char_per_batch",str(batch_chars),"--accum_gradients",str(accum_gradients),"--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper","10","--random_seed","83017"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert g.span_candidates=="all" and g.inference_mode=="old"
    manager=ExtractManager()
    def blob_id(path):
        data = path.read_bytes()
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    blob = blob_id(args.checkpoint)
    status_blob = blob_id(args.checkpoint.with_name("pilot-status.json"))
    state, checkpoint_status=read_checkpoint(args.checkpoint, blob, status_blob)
    assert state["paired_arm"] == "0"
    assert state["version"]==1 and state["step"]==args.step and state["phase"]=="post_step"
    assert state["variant"]==profile_variant
    assert state["manifest"]==manifest and state["threads"]==4
    saved=state["summary"]
    assert saved["completed_steps"]==args.step
    assert checkpoint_status==saved
    assert saved["configuration"]["random_seed"]==83017
    recorded = saved["evaluations"]["0_3000"]
    for field, expected in (("prefix_top_k_diagnostic", EXPECTED_A), ("blind_span_top_k", EXPECTED_C)):
        assert tuple(recorded[field][f"A@{k}"]["matches"] for k in K) == expected
        assert all(recorded[field][f"A@{k}"]["eligible_gold"] == N for k in K)
    print("FROZEN_CHECKPOINT_GATE_PASS", args.profile, args.step, run, job, commit, blob, flush=True)
    actual=json.loads(json.dumps(g.as_dict(),default=str))
    ignore={"data_path","vocab_path","log_dir"}
    assert {k:v for k,v in actual.items() if k not in ignore}=={
        k:v for k,v in saved["configuration"].items() if k not in ignore}, "Configuration changed"
    trainer,evaluator=manager.trainer,manager.evaluator
    manager.model.load_state_dict(state["model"],strict=True)
    for name,value in state["schedule"].items():
        setattr(trainer,name,value)
    for name,value in state["counters"].items():
        trainer.tracker[name]._pbar.count=value
    evaluator.dl.batch_sampler.idx_batches=state["eval_batches"]
    restore_rng(state["rng"])
    assert trainer.global_step==args.step
    assert len(evaluator.dl.dataset)==3879
    manager.model.requires_grad_(False)
    manager.model.eval()
    a=args
    for f,sha in PINS.items():
        p=corpus if f=="corpus" else getattr(a,f)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha, f
    surface_books,chunks=recover_book_chunks(a.wulfila,corpus)
    ev,model=evaluator,manager.model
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
            native_positions={i for s,e in path for i in range(s,e+1)}
            background_positions={i for s,e in proposed for i in range(s,e+1)}
            fold[family]["A_covered_chars"]+=len(native_positions)
            fold[family]["B_covered_chars"]+=len(background_positions)
            total["covered_positions_A_only"]+=len(native_positions-background_positions)
            total["covered_positions_B_only"]+=len(background_positions-native_positions)
            for arm,p in (("A",path),("B",proposed)):
                for s,e in p:
                    total[f"{arm}_length_{e-s+1}"]+=1
            def fixed(p):
                return {s:top_pairs(raw[i],lens,minimum,s,[e-s+1-minimum],False) for s,e in p}
            A=fixed(path)
            B=A if proposed==path else fixed(proposed)
            G={s:top_pairs(raw[i],lens,minimum,s,[ix for ix in range(raw.shape[2])
                     if s+ix+minimum<=n and viable[i,s,ix]],False) for s,_ in path}
            assert all(x[1]<y[0] for x,y in zip(proposed,proposed[1:]))
            C={}
            for start in sorted({s+d for s,_ in path for d in (-1,0,1) if 0<=s+d<n}):
                valid=[ix for ix in range(raw.shape[2]) if start+ix+minimum<=n and viable[i,start,ix]]
                if valid:
                    C[start]=top_pairs(raw[i],lens,minimum,start,valid,False)
            pools={"A":A,"G":G,"B":B,"C":C}
            for k in K:
                budgets={arm:sum(min(k,len(x[0])) for x in pool.values()) for arm,pool in pools.items()}
                assert budgets["A"]==budgets["B"]==budgets["G"],"per-sentence budget differs"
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
        ev.evaluate("0_"+str(a.step))
    assert all(torch.equal(x.rename(None).cpu(),state["model"][k].cpu()) for k,x in model.state_dict().items())
    trainer.metric_writer.close()
    observed={arm:{kind:tuple(metric[kind,arm][k] for k in K)
                   for kind in ("prefix","exact")} for arm in ("A","G","B","C")}
    gate=(len(rows)==N and stats["sentences"]==3879 and observed["A"]["prefix"]==EXPECTED_A
          and observed["C"]["prefix"]==EXPECTED_C and stats["native_path_suboptimal_under_uniform"]==0
          and all(total[f"A_pairs_at_{k}"]==total[f"B_pairs_at_{k}"] for k in K))
    fold_out={k:{**v,"exact_top10_delta_hits":v["exact_B_10"]-v["exact_A_10"]}
              for k,v in fold.items()}
    sign=collections.Counter("positive" if v["exact_top10_delta_hits"]>0 else
          "negative" if v["exact_top10_delta_hits"]<0 else "tied"
          for k,v in fold_out.items() if k!="ambiguous_unchanged" and v["gold"]>0)
    summary={"gate_pass":gate,"checkpoint":a.step,"profile":a.profile,"all_gold":len(rows),
             "checkpoint_source":{"run":run,"job":job,"git_commit":commit,"git_blob":blob,
                                  "status_blob":status_blob,"artifact":15847320771,"phase":"post_step"},
             "paired_exact":sentence_ci(rows) if gate else {},
             "fold_sign_exact_top10":dict(sign) if gate else {},"metrics":observed if gate else {"A":observed["A"],"C":observed["C"]},
             "transitions_A_B":{f"{kind}_{k}":dict(v) for (kind,k),v in transitions.items()} if gate else {},
             "stats":dict(stats),"budgets_and_coverage":dict(total),"book_fit":prior.stats,
             "folds":fold_out if gate else {},
             "objective":"old Viterbi with original span log scores; centered alpha=0.5 orthographic trigram only on skips; exact native span count and emitted pairs in every sentence",
             "interpretation":"Transductive Biblical Gothic development experiment; language background trained leaving the whole test book and exact duplicate surfaces out. Frozen checkpoint trained on entire Biblical corpus."}
    (a.out/"summary.json").write_text(encode_evidence(summary,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    if gate:
        (a.out/"occurrences.jsonl").write_text("".join(encode_evidence(x)+"\n" for x in rows),encoding="utf-8")
    print("GOTHIC_BACKGROUND_ROBUSTNESS_SUMMARY",encode_evidence(summary),flush=True)
    if not gate:
        raise SystemExit("Native/reference/DP/budget gate failed; do not interpret variant")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("sample","vocab","checkpoint","wulfila","out"):
        p.add_argument("--"+opt,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--profile",required=True,choices=("400x1",))
    p.add_argument("--step",required=True,choices=(3000,),type=int)
    main(p.parse_args())
