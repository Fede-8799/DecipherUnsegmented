"""Frozen Gothic paired start-window lexical calibration, no training; gold is scoring only."""
from bisect import bisect_left
from itertools import combinations
from math import isfinite, log
import argparse, collections, hashlib, json, os, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from run_gothic_full_native import (load_pilot_inputs, restore_rng, count_prefix_hits,
    initiate, reg, patch_named_tensors, register_tensor_cls, LogTensor, parse_args,
    show_args, set_random_seeds, g, ExtractManager)
K = (1, 5, 10)
N = 7066
EXPECTED = {2600: (2317,2863,2896),3000: (2283,2477,2815)}
REFERENCE = {
    "A": (2317, 2863, 2896),
    "C": (2579, 3427, 3978),
    "G": (2194, 2797, 3210),
}

def select_spans(scores, budget):
    """Maximize cardinality up to budget, then summed best raw log-likelihood."""
    spans = sorted(scores, key=lambda x:(x[1], x[0]))
    ends = [e for _,e in spans]
    opts = [[(0., ())]+[None]*budget]
    for i, (s,e) in enumerate(spans):
        prev = opts[bisect_left(ends,s,0,i)]
        cur = opts[-1].copy()
        for k in range(1,budget+1):
            if prev[k-1] is not None:
                val, chosen = prev[k-1]
                take = (val+scores[s,e], chosen+((s,e),))
                skip = cur[k]
                if skip is None or take[0] > skip[0] or (take[0] == skip[0] and take[1] < skip[1]):
                    cur[k] = take
        opts.append(cur)
    return next(x[1] for x in reversed(opts[-1]) if x is not None)

LOG_MIN_GAIN=log(2.0)
S_EXPECTED={"prefix":(2168,2613,2650),"exact":(1890,2148,2168)}

def anchored_path(options):
    """One interval per native anchor, in order and nonoverlapping."""
    states={-1:(0.0, ())}
    for choices in options:
        updated={}
        for s,e,gain in choices:
            for old_end,(old_score,prev) in states.items():
                if old_end >= s:
                    continue
                take=(old_score+gain,prev+((s,e),))
                best=updated.get(e)
                if best is None or take[0]>best[0] or (take[0]==best[0] and take[1]<best[1]):
                    updated[e]=take
        assert updated, "Native path must be nonoverlapping and feasible"
        states=updated
    return min(states.values(),key=lambda x:(-x[0],x[1]))[1]

def lexical_contrast(matrix,s,e,minimum):
    """Best stem versus a uniform mixture of viable stems on the same interval."""
    values=matrix[s,e-s+1-minimum]
    values=values[torch.isfinite(values)&(values>-9999.0)].double()
    if not len(values):
        return None
    return len(values),float(values.max()-torch.logsumexp(values,dim=0)+log(len(values)))

def calibrated_start_path(matrix,minimum,decoded,A,intervals):
    options,details=[],[]
    for s,e in sorted(decoded.items()):
        native=lexical_contrast(matrix,s,e,minimum)
        assert native is not None and A[s][0]
        nv,base=native
        choices=[(s,e,0.0)]
        considered=[]
        for delta in (-1,1):
            a,b=s+delta,e+delta
            if (a,b) not in intervals:
                continue
            other=lexical_contrast(matrix,a,b,minimum)
            if other is None or other[0]!=nv:
                continue
            gain=other[1]-base
            considered.append((a,b,gain))
            if gain>LOG_MIN_GAIN:
                choices.append((a,b,gain-LOG_MIN_GAIN))
        details.append({"native":[s,e],"candidate_gains":considered})
        options.append(choices)
    picked=anchored_path(options)
    assert len(picked)==len(A)
    assert all(e<t for (_,e),(t,_) in zip(picked,picked[1:]))
    assert all(e-s==b-a for ((s,e),(a,b)) in zip(sorted(decoded.items()),picked))
    return picked,details

def cluster_ci(rows,metric_suffix,k,n_sentences=3879,reps=1999):
    """Paired sentence bootstrap on complete sentences, including zero-gold sentences."""
    den=np.zeros(n_sentences,dtype=np.int64)
    diff=np.zeros(n_sentences,dtype=np.int64)
    for r in rows:
        s=r["sentence_index"]
        den[s]+=1
        diff[s]+=int(0<r["X"+metric_suffix]<=k)-int(0<r["A"+metric_suffix]<=k)
    rng=np.random.default_rng(51904)
    draws=[]
    for n in range(0,reps,100):
        ids=rng.integers(0,n_sentences,size=(min(100,reps-n),n_sentences))
        D=den[ids].sum(axis=1)
        assert np.all(D>0)
        draws.extend((100*diff[ids].sum(axis=1)/D).tolist())
    lo,hi=np.quantile(draws,[0.025,0.975])
    return {"estimate_pp":100*int(diff.sum())/int(den.sum()),"95pct_pp":[lo,hi],
            "resamples":reps,"seed":51904,"clusters":n_sentences,"unit":"sentence (paired)"}

def partition(start, compatible, hit):
    if hit:
        assert start and compatible
        return "hit"
    return "start_missing" if not start else ("boundary_missing_given_start" if not compatible else "lexical_rank_miss_given_compatible_span")

def numpy_json_scalar(value):
    """Keep NumPy scalars numeric; reject unsupported objects."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def encode_evidence(value, **kwargs):
    return json.dumps(value, default=numpy_json_scalar, allow_nan=False, **kwargs)


def serialization_selftest():
    trace = {"sentence_index": np.int64(1), "native_spans": [(np.int64(2), np.int32(5))],
             "selected_spans": [(np.int64(3), 8)], "uncovered_positions": np.int64(16)}
    summary = {"denominator": np.int64(7066), "gate_pass": np.bool_(True),
               "anomalies": collections.Counter(pairs=np.uint64(10)),
               "results": {"A": {"A@10": {"accuracy": np.float32(0.5)}}}}
    a=json.loads(encode_evidence(trace))
    assert a=={"sentence_index": 1, "native_spans": [[2, 5]], "selected_spans": [[3, 8]],
               "uncovered_positions": 16}
    assert all(type(v) is int for span in a["native_spans"]+a["selected_spans"] for v in span)
    b=json.loads(encode_evidence(summary,indent=2,sort_keys=True))
    assert type(b["denominator"]) is int and b["denominator"]==7066 and b["gate_pass"] is True
    assert type(b["anomalies"]["pairs"]) is int and b["anomalies"]["pairs"]==10
    assert b["results"]["A"]["A@10"]["accuracy"]==0.5
    for value,exc in [(np.array([1]),TypeError), (object(),TypeError), (np.float32("nan"),ValueError)]:
        try:
            encode_evidence({"unsupported":value})
        except exc:
            continue
        raise AssertionError(f"JSON encoding incorrectly accepted {type(value).__name__}")
    print("GLOBAL_DIAGNOSTICS_NUMPY_SERIALIZATION_PASS")


def selftest():
    serialization_selftest()
    assert anchored_path([[(1,2,0.),(2,3,3.)],[(3,4,0.),(4,5,2.)]])==((2,3),(4,5))
    assert anchored_path([[(1,2,0.),(2,3,1.)],[(3,4,0.)]])==((1,2),(3,4))
    assert anchored_path([])==()
    import random
    rng=random.Random(7)
    for _ in range(50):
        scores={(s,e): rng.randint(-9,-1) for s in range(4) for e in range(s,min(5,s+2))}
        for limit in range(4):
            choices=[sp for n in range(limit+1) for sp in combinations(scores,n)
                     if all(a[1]<b[0] for a,b in zip(sp,sp[1:]))]
            expected=min(choices,key=lambda sp:(-len(sp),-sum(scores[x] for x in sp),sp))
            assert select_spans(scores,limit)==expected
    assert select_spans({},0)==()
    assert [partition(*x) for x in [(0,0,0),(1,0,0),(1,1,0),(1,1,1)]] == [
        "start_missing","boundary_missing_given_start","lexical_rank_miss_given_compatible_span","hit"]
    print("GLOBAL_DIAGNOSTICS_SYNTHETIC_PASS")


def top_pairs(matrix, lengths, minimum, start, indices, normalized):
    ix = list(indices)
    raw = matrix[start, ix, :]
    valid = torch.isfinite(raw) & (raw > -9999.0)
    scores = raw / lengths if normalized else raw
    scores = scores.masked_fill(~valid, float("-inf")).reshape(-1)
    order = torch.argsort(scores, descending=True, stable=True)
    ties = {k:len(order)>k and bool(torch.isfinite(scores[order[k-1]]))
             and bool(scores[order[k-1]]==scores[order[k]]) for k in K}
    pairs = []
    for j in order[:10].tolist():
        if torch.isfinite(scores[j]):
            p,v = divmod(j,matrix.shape[-1])
            pairs.append((start,start+ix[p]+minimum-1,v))
    return pairs,ties

def rank_for(pool, spans, ids, exact=False):
    return min((rank for start,end in spans
        for rank,(s,e,v) in enumerate(pool.get(start,([],{}))[0],1)
        if s==start and (e==end if exact else e<=end) and v in ids),default=0)

def main(args):
    selftest()
    tests = ("A","C","G","S","X")
    assert args.mode=="global"
    corpus,manifest=load_pilot_inputs(args)
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    args.out.mkdir(parents=True,exist_ok=True)
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),
        "--vocab_path",str(args.vocab),"--log_dir",str(args.out / "native-logs"),
        "--char_per_batch","400","--accum_gradients","1","--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper","10","--random_seed","74823"]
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
    state=torch.load(args.checkpoint,map_location="cpu")
    assert state["version"]==1 and state["step"]==args.step and state["phase"]=="pre_eval"
    assert state["variant"]=="fresh_full_scheduled_100_10_native_400x1_v1"
    assert state["manifest"]==manifest and state["threads"]==4
    saved=state["summary"]
    assert saved["completed_steps"]==args.step
    assert json.loads(args.checkpoint.with_name("pilot-status.json").read_text())==saved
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
    vocab=evaluator.vocab
    vmap={v:i for i,v in enumerate(vocab)}
    assert len(vocab)==len(vmap)==633
    lengths=torch.tensor([len(v) for v in vocab],dtype=torch.float32)
    original={"gold":0,**{k:0 for k in K}}
    rows, traces, anomalies=[], [], collections.Counter()
    orig_annotate=evaluator._get_annotations_for_batch
    sentence_index=0

    def observe(ret,batch):
        nonlocal sentence_index
        records=orig_annotate(ret,batch)
        raw=ret.extracted.matches.raw_ll
        count_prefix_hits(records,raw,vocab,g.min_word_length,K,original)
        raw=raw.rename(None).cpu()
        viable=ret.extracted.viable_spans.viable.rename(None).cpu()
        for i,record in enumerate(records):
            matrix=raw[i]
            n=int(batch.lengths[i].item())
            assert matrix.shape[-1]==len(vocab) and viable[i].shape==matrix.shape[:2]
            anomalies["nonfinite_viable_scores"]+=int((~torch.isfinite(matrix[viable[i]])).sum())
            decoded={}
            for prediction in record.pred.segments:
                span,=prediction.single_segments
                if span.start in decoded:
                    anomalies["duplicate_decoder_start"]+=1
                decoded[span.start]=span.end
            A,G,C={},{},{}
            minimum=g.min_word_length
            def valid_indices(start):
                if not 0<=start<matrix.shape[0]:
                    return []
                return [j for j in range(matrix.shape[1])
                    if start+j+minimum<=n and bool(viable[i,start,j])]
            for start,end in decoded.items():
                j=end-start+1-minimum
                assert j in valid_indices(start)
                A[start]=top_pairs(matrix,lengths,minimum,start,[j],False)
                G[start]=top_pairs(matrix,lengths,minimum,start,valid_indices(start),False)
            # Reproduce C exactly: same +/-1 starts, all viable lengths, raw stable ranking.
            for start in sorted({s+d for s in decoded for d in (-1,0,1) if 0<=s+d<n}):
                js=valid_indices(start)
                if js:
                    C[start]=top_pairs(matrix,lengths,minimum,start,js,False)
            pools={"A":A,"G":G,"C":C}
            budget=len(A)
            trace={"sentence_index":sentence_index,"sentence_length":n,"native_spans":sorted(decoded.items())}
            if args.mode=="global":
                # Use intervals that C actually proposed in its Top 10, plus native spans as a feasible fallback.
                intervals={(s,e) for pairs,_ in C.values() for s,e,_ in pairs}
                c_intervals=set(intervals)
                intervals.update((s,e) for s,e in decoded.items() if A[s][0])
                # Score with the best finite raw lexical score for each fixed interval.
                fixed={}
                scores={}
                for s,e in sorted(intervals):
                    slot=top_pairs(matrix,lengths,minimum,s,[e-s+1-minimum],False)
                    if slot[0]:
                        fixed[s,e]=slot
                        _,_,v=slot[0][0]
                        score=float(matrix[s,e-s+1-minimum,v])
                        assert isfinite(score)
                        scores[s,e]=score
                selected=select_spans(scores,budget)
                assert len(selected)<=budget and all(e<t for (_,e),(t,_) in zip(selected,selected[1:]))
                # Pair each selected interval to an ordered native slot; cap every emitted rank at that slot's budget.
                S={}
                for (s,e), (_, (native_pairs,_)) in zip(selected,sorted(A.items())):
                    pairs,ties=fixed[s,e]
                    cap=len(native_pairs)
                    S[s]=(pairs[:cap],{k:b and k<cap for k,b in ties.items()})
                pools["S"]=S
                picked,delta=calibrated_start_path(matrix,minimum,decoded,A,c_intervals)
                X={}
                for (s,e),(anchor,_) in zip(picked,sorted(decoded.items())):
                    p,t=fixed[s,e]
                    cap=len(A[anchor][0])
                    X[s]=(p[:cap],{k:b and k<cap for k,b in t.items()})
                    anomalies["X_shifted_anchors"]+=int(s!=anchor)
                pools["X"]=X
                trace["X_selected_spans"]=picked
                trace["X_lexical_contrasts"]=delta
                trace["selected_spans"]=selected
                trace["intervals_considered"]=len(scores)
                trace["uncovered_positions"]=n-sum(e-s+1 for s,e in selected)
                if len(selected)!=budget: anomalies["global_span_budget_shortfall_sentences"]+=1
            for key,pool in pools.items():
                counts={str(k):sum(min(k,len(p)) for p,_ in pool.values()) for k in K}
                trace[key]={"starts":len(pool),"pairs":counts}
                anomalies[key+"_proposed_starts"]+=len(pool)
                for k in K:
                    anomalies[key+"_emitted_pairs_at_"+str(k)]+=counts[str(k)]
            if args.mode=="global":
                for k in K:
                    a=trace["A"]["pairs"][str(k)]
                    s=trace["S"]["pairs"][str(k)]
                    assert trace["X"]["starts"]==trace["A"]["starts"]
                    assert trace["X"]["pairs"][str(k)]==a, "X must emit exactly the native per-sentence budget"
                    assert s<=a
                    if s!=a:
                        anomalies["global_pair_budget_shortfall_at_"+str(k)]+=a-s
                traces.append(trace)
            for gold_index,gold in enumerate(record.gold.segments):
                spans=[(s.start,s.end) for s in gold.single_segments]
                ids={vmap[v] for v in gold.aligned_contents if v in vmap}
                if not ids:
                    anomalies["gold_missing_vocab"]+=1
                row={"sentence_index":sentence_index,"gold_index":gold_index,
                    "sentence":str(record.gold.content),"gold_spans":spans,
                    "gold_stems":sorted(map(str,gold.aligned_contents)),
                    "decoder_compatible":any(s in decoded and decoded[s]<=e for s,e in spans),
                    "decoder_start_present":any(s in decoded for s,e in spans),
                    "decoder_exact_boundary":any(decoded.get(s)==e for s,e in spans),
                    "gold_has_vocab":bool(ids)}
                for key,pool in pools.items():
                    row[key+"_rank"]=rank_for(pool,spans,ids)
                    row[key+"_exact_rank"]=rank_for(pool,spans,ids,exact=True)
                rows.append(row)
            sentence_index+=1
        return records
    with torch.no_grad(),patch.object(evaluator,"_get_annotations_for_batch",observe):
        metrics=evaluator.evaluate("0_"+str(args.step))
    assert sentence_index==3879 and len(rows)==original["gold"]==N
    assert int(metrics.prf_exact_content_total_correct.total)==N
    for key,value in manager.model.state_dict().items():
        assert torch.equal(value.cpu(),state["model"][key].cpu()),"Model changed: "+key
    results={}
    for key in tests:
        results[key]={}
        for metric,suf in (("prefix","_rank"),("exact","_exact_rank")):
            results[key][metric]={}
            for k in K:
                hits=sum(0<r[key+suf]<=k for r in rows)
                results[key][metric]["A@"+str(k)]={"matches":hits,"eligible_gold":N,"accuracy":hits/N}
    check={key:tuple(results[key]["prefix"]["A@"+str(k)]["matches"] for k in K) for key in REFERENCE}
    native=tuple(original[k] for k in K)
    s_observed={m:tuple(results["S"][m]["A@"+str(k)]["matches"] for k in K) for m in S_EXPECTED}
    gate=check==REFERENCE and native==REFERENCE["A"] and s_observed==S_EXPECTED
    assert anomalies["X_proposed_starts"]==anomalies["A_proposed_starts"]
    ci4={m:{str(k):cluster_ci(rows,suf,k) for k in K}
         for m,suf in (("prefix","_rank"),("exact","_exact_rank"))} if gate else {}
    partitions={}
    for metric,suf,compatible in (("prefix","_rank","decoder_compatible"),
                                  ("exact","_exact_rank","decoder_exact_boundary")):
        partitions[metric]={}
        for k in K:
            counts=collections.Counter(); paired={key:collections.Counter() for key in tests if key!="A"}
            recovered={key:collections.Counter() for key in paired}
            for row in rows:
                ah=0<row["A"+suf]<=k
                label=partition(row["decoder_start_present"],row[compatible],ah)
                row[metric+"_A_partition_at_"+str(k)]=label
                counts[label]+=1
                for key in paired:
                    xh=0<row[key+suf]<=k
                    paired[key][f"{int(ah)}->{int(xh)}"]+=1
                    if not ah and xh:
                        recovered[key][label]+=1
            assert sum(counts.values())==N
            assert all(sum(x.values())==N for x in paired.values())
            partitions[metric][str(k)]={"native_partition":counts,"transition_vs_native":paired,
                                       "recovered_by_native_failure":recovered}
    payload=dict(step=args.step,mode=args.mode,gate_pass=gate,reference_expected=REFERENCE,
        calibration={"arm":"X", "X_equal_per_sentence_budget":True, "X_equal_coverage_length":True,
            "effect_vs_A_cluster_bootstrap":ci4, "S_reference_expected":S_EXPECTED, "S_reference_observed":s_observed,
            "decision_threshold_log":LOG_MIN_GAIN,
            "objective":"One fixed-length interval per native anchor, +/-1 from C only, or native. Lexical contrast = best log likelihood minus uniform-mixture log likelihood on the same window. Only same finite stem count, gains > ln(2); maximize gains after penalty with globally ordered nonoverlap. Equal lengths hold skipped character count fixed; no explicit learned background for skipped characters."},
        reference_observed=check,native_A=native,denominator=N,anomalies=dict(anomalies),
        results=results if gate else {"A":results["A"]},partitions=partitions if gate else {},
        corpus_split="full corpus, transductive; not held-out",
        selection="One compatible set; at most native count; maximize count then sum of raw best scores. Uncovered gaps allowed.",
        candidates="C top-ten intervals plus native fallback; fixed-boundary lexical alternatives, capped by ordered native slots.",
        equal_emitted_pair_budget=(all(anomalies["global_pair_budget_shortfall_at_"+str(k)]==0 for k in K)
                                  if args.mode=="global" else None),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        manifest=manifest,scientific_configuration=saved["configuration"])
    if gate:
        with (args.out/"occurrences.jsonl").open("w",encoding="utf-8") as f:
            for row in rows:
                f.write(encode_evidence(row,ensure_ascii=False)+"\n")
        if traces:
            with (args.out/"budget-traces.jsonl").open("w",encoding="utf-8") as f:
                for trace in traces:
                    f.write(encode_evidence(trace)+"\n")
    summary_text=encode_evidence(payload,indent=2,sort_keys=True)
    (args.out/"summary.json").write_text(summary_text+"\n",encoding="utf-8")
    print("START_CALIBRATION_SUMMARY",encode_evidence(payload),flush=True)
    manager.trainer.metric_writer.close()
    if not gate:
        raise SystemExit("Baseline mismatch; do not interpret other tests")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sample","vocab","checkpoint","out"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--step",type=int,required=True,choices=(2600,))
    p.add_argument("--mode",choices=("global","partition"),required=True)
    main(p.parse_args())
