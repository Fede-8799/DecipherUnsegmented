"""Budget-controlled frozen Gothic audit: G fixed starts/all lengths; H quota; I/J nonoverlapping anchors only. Alternative pairs may overlap. Never trains."""
import argparse, collections, hashlib, json, os, sys
from pathlib import Path
from unittest.mock import patch
import torch
from run_gothic_full_native import (load_pilot_inputs, restore_rng, count_prefix_hits,
    initiate, reg, patch_named_tensors, register_tensor_cls, LogTensor, parse_args,
    show_args, set_random_seeds, g, ExtractManager)
K = (1, 5, 10)
N = 7066
EXPECTED = {2600: (2317,2863,2896),3000: (2283,2477,2815)}
TESTS = ("A","G","H","I","J","D")
ORACLE = {"D"}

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
    rows,anomalies=[],collections.Counter()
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
            A,G,H,I,J={},{},{},{},{}
            minimum=g.min_word_length
            def valid_indices(start):
                if not 0<=start<matrix.shape[0]:
                    return []
                return [j for j in range(matrix.shape[1])
                    if start+j+minimum<=n and bool(viable[i,start,j])]
            # Candidate generation independent of gold.
            for start,end in decoded.items():
                j=end-start+1-minimum
                assert j in valid_indices(start)
                A[start]=top_pairs(matrix,lengths,minimum,start,[j],False)
                G[start]=top_pairs(matrix,lengths,minimum,start,valid_indices(start),False)
            # Same per-sentence start budget as A. No gold in proposal generation.
            starts=sorted({s+d for s in decoded for d in (-1,0,1) if 0<=s+d<n})
            candidates={s:top_pairs(matrix,lengths,minimum,s,valid_indices(s),False)
                        for s in starts if valid_indices(s)}
            def confidence(s,pool):
                a,b,v=pool[s][0][0]
                return float(matrix[a,b-a+1-minimum,v])
            ranked=sorted((s for s in candidates if candidates[s][0]),
                          key=lambda s:(-confidence(s,candidates),s))
            budget=len(A)
            H={s:candidates[s] for s in ranked[:budget]}
            anchors=[]
            for s in ranked:
                if len(I)>=budget: break
                a,b,_=candidates[s][0][0]
                if all(b<x or a>y for x,y in anchors):
                    I[s]=candidates[s]; anchors.append((a,b))
            anchors=[]
            for s in sorted(decoded):
                for t in sorted((t for t in (s-1,s,s+1)
                                 if t in candidates and candidates[t][0] and t not in J),
                                key=lambda t:(-confidence(t,candidates),t)):
                    a,b,_=candidates[t][0][0]
                    if all(b<x or a>y for x,y in anchors):
                        J[t]=candidates[t]; anchors.append((a,b)); break
            pools={"A":A,"G":G,"H":H,"I":I,"J":J}
            for key,pool in pools.items():
                assert len(pool)<=budget
                anomalies[key+"_proposed_starts"]+=len(pool)
                for k in K:
                    anomalies[key+"_emitted_pairs_at_"+str(k)]+=sum(min(k,len(p)) for p,_ in pool.values())
                    anomalies[key+"_ties_at_"+str(k)]+=sum(int(t.get(k,False)) for _,t in pool.values())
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
                    "H_start_present":any(s in H for s,e in spans)}
                for key,pool in pools.items():
                    row[key+"_rank"]=rank_for(pool,spans,ids)
                    for k in K:
                        row[key+"_tie"+str(k)]=any(pool.get(s,([],{}))[1].get(k,False) for s,e in spans)
                for key,norm,exact in (("D",False,True),):
                    ranks,ties=[],{k:False for k in K}
                    for s,e in spans:
                        js=valid_indices(s)
                        if exact:
                            j=e-s+1-minimum
                            js=[j] if j in js else []
                        if not js:
                            continue
                        pool={s:top_pairs(matrix,lengths,minimum,s,js,norm)}
                        rank=rank_for(pool,[(s,e)],ids,exact=exact)
                        if rank:
                            ranks.append(rank)
                        for k in K:
                            ties[k]|=pool[s][1][k]
                    row[key+"_rank"]=min(ranks,default=0)
                    for k in K:
                        row[key+"_tie"+str(k)]=ties[k]
                for key in TESTS:
                    for k in K:
                        row[key+"_hit"+str(k)]=0<row[key+"_rank"]<=k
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
    for key in TESTS:
        results[key]={"oracle":key in ORACLE}
        for k in K:
            hits=sum(r[key+"_hit"+str(k)] for r in rows)
            results[key]["A@"+str(k)]={"matches":hits,"eligible_gold":N,"accuracy":hits/N}
    actual_a=tuple(results["A"]["A@"+str(k)]["matches"] for k in K)
    native_a=tuple(original[k] for k in K)
    gate=actual_a==native_a==EXPECTED[args.step]
    with (args.out/"occurrences.jsonl").open("w",encoding="utf-8") as f:
        for row in rows:
            if not gate:
                row={k:v for k,v in row.items() if not any(k.startswith(t+"_") for t in TESTS if t!="A")}
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    overlaps={}
    for k in K:
        tag="_hit"+str(k)
        misses=[r for r in rows if not r["A"+tag]]
        overlaps[str(k)]={
            "A_misses":len(misses),
            "A_miss_partition":dict(collections.Counter(
                "incompatible_decoder_span" if not r["decoder_compatible"] else "rank_failure_on_compatible_span" for r in misses)),
            "segmentation_x_exact_oracle_failure_among_A_misses":dict(collections.Counter(
                "segfail="+str(not r["decoder_compatible"])+",Dfail="+str(not r["D"+tag]) for r in misses)),
            "paired_vs_A":{key:dict(collections.Counter(
                str(int(r["A"+tag]))+"->"+str(int(r[key+tag])) for r in rows)) for key in TESTS if key!="A"},
            "G_H_recovery_overlap":dict(collections.Counter(
                "G="+str(int(r["G"+tag]))+",H="+str(int(r["H"+tag])) for r in misses))}
    payload=dict(step=args.step,gate_pass=gate,expected_A=EXPECTED[args.step],native_A=native_a,
        audit_A=actual_a,results=results if gate else {"A":results["A"]},
        overlaps=overlaps if gate else {},anomalies=dict(anomalies),denominator=N,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        manifest=manifest,scientific_configuration=saved["configuration"])
    (args.out/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print("AUDIT_SUMMARY",json.dumps(payload),flush=True)
    manager.trainer.metric_writer.close()
    if not gate:
        raise SystemExit("Baseline mismatch; do not interpret other tests")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sample","vocab","checkpoint","out"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--step",type=int,required=True,choices=(2600,3000))
    main(p.parse_args())
