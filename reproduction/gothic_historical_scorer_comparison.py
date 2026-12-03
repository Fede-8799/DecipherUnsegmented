"""Apply three boundary rules to one identical frozen native ranked candidate set."""
import argparse
import collections
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from xib.aligned_corpus.corpus import Segment, SingleSegment
from gothic_frozen_robustness import read_checkpoint
from run_gothic_full_native import (
    load_pilot_inputs, restore_rng, count_prefix_hits, initiate, reg, patch_named_tensors,
    register_tensor_cls, LogTensor, parse_args, show_args, set_random_seeds, g, ExtractManager,
)

STEP = 2600
N = 7066
K = (1, 5, 10)
RULES = ("exact", "prefix", "historical_use_stem")
CHECKPOINT = "88d4de0992a1187fda6e8fd9d7e62b49a659d475"
BLOB = "292f4ce35d3c61e8a2b71a37410ecb642645aec5"
STATUS_BLOB = "1b9c00acb8a4dd6cf9fda195e5988c97eb746557"
EXPECTED_PREFIX = (2317, 2863, 2896)
EXPECTED_EXACT_TOP10 = 2559
SOURCE = "https://github.com/j-luo93/xib/blob/50dd1d4/xib/aligned_corpus/corpus.py#L201-L231"


def boundary_hits(span, bounds, full_bounds):
    start, end = span
    ws, we = full_bounds
    ends = [e for s, e in bounds if s == start]
    return (end in ends, any(end <= e for e in ends),
            ws <= start and end <= we and bool(ends))


def best_ranks(gold, candidate_pools, vocab):
    gold_spans = [(int(s.start), int(s.end)) for s in gold.single_segments]
    full = int(gold.full_form_start), int(gold.full_form_end)
    assert gold_spans and all(full[0] <= s <= e <= full[1] for s, e in gold_spans)
    results = {rule:[] for rule in RULES}
    relevant_starts = sorted({s for s,_ in gold_spans})
    for start in relevant_starts:
        if start not in candidate_pools:
            continue
        end, indices, _, _ = candidate_pools[start]
        for rank, idx in enumerate(indices, 1):
            word = vocab[idx]
            pred = Segment([SingleSegment(start, end, word)], {word})
            lexical = word in gold.aligned_contents
            boundary = boundary_hits((start, end), gold_spans, full)
            native_historical = pred.has_correct_prediction(gold)
            assert native_historical == (lexical and boundary[2])
            if lexical:
                for key, ok in zip(RULES, boundary):
                    if ok:
                        results[key].append((rank, start, end, idx))
    return {k:min((r for r,*_ in xs),default=0) for k,xs in results.items()}, results


def synthetic_gate():
    a,b,c="alpha","beta","gamma"
    fake=Segment([SingleSegment(3,5,a), SingleSegment(3,6,b), SingleSegment(5,8,b)], {a,b}, 2,10)
    vocab=[a,b,c]
    for start,end,stem,expected in (
        (3,5,0,(1,1,1)), (3,6,1,(1,1,1)), (3,4,0,(0,1,1)),
        (3,9,1,(0,0,1)), (3,11,1,(0,0,0)), (2,5,0,(0,0,0)),
        (3,5,2,(0,0,0)), (5,8,1,(1,1,1)),
    ):
        rank,_=best_ranks(fake,{start:(end,[stem],[],{})},vocab)
        assert tuple(rank.values())==expected
        pred=Segment([SingleSegment(start,end,vocab[stem])], {vocab[stem]})
        assert pred.has_correct_prediction(fake)==bool(expected[-1])
    rank,matches=best_ranks(fake,{3:(9,[2,1,0],[],{}),5:(8,[0,1],[],{})},vocab)
    assert tuple(rank.values())==(1,1,1) and len(matches["historical_use_stem"])==4
    raw=torch.tensor([-5.,-5.,-2.,-1e5,-5.])
    pool, _, ties=rank_scores(raw)
    assert pool==[2,0,1,4] and ties["1"] is False and ties["5"] is False
    assert rank_scores(torch.tensor([-2.,-2.,-3.]))[2]["1"] is True
    print("HISTORICAL_RULE_SYNTHETIC_PASS",flush=True)


def rank_scores(scores):
    # Exactly the fork's Top-k rule: descending raw scores, ties stable in vocabulary order.
    order=torch.argsort(scores,descending=True,stable=True)[:max(K)+1].tolist()
    ids=[int(j) for j in order[:max(K)] if bool(scores[j]>-9999.0)]
    vals=[float(scores[j]) for j in ids]
    ties={str(k): len(order)>k and bool(torch.isfinite(scores[order[k-1]]))
          and bool(scores[order[k-1]]>-9999.0) and bool(scores[order[k-1]]==scores[order[k]]) for k in K}
    assert all(torch.isfinite(scores[j]) for j in ids),"Non-finite candidate selected by fork scorer"
    return ids,vals,ties


def main(args):
    batch_chars,accum_gradients,profile_variant=400,1,"fresh_full_scheduled_100_10_native_400x1_v1"
    corpus,manifest=load_pilot_inputs(args)
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    args.out.mkdir(parents=True,exist_ok=True)
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(corpus),
        "--vocab_path",str(args.vocab),"--log_dir",str(args.out / "native-logs"),
        "--char_per_batch",str(batch_chars),"--accum_gradients",str(accum_gradients),"--eval_interval","100",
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
    state, checkpoint_status=read_checkpoint(args.checkpoint, BLOB, STATUS_BLOB)
    assert state["version"]==1 and state["step"]==STEP and state["phase"]=="pre_eval"
    assert state["variant"]==profile_variant
    assert state["manifest"]==manifest and state["threads"]==4
    saved=state["summary"]
    assert saved["completed_steps"]==STEP
    assert checkpoint_status==saved
    assert saved["configuration"]["random_seed"]==74823
    print("FROZEN_CHECKPOINT_GATE_PASS", STEP, CHECKPOINT, BLOB, flush=True)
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
    assert trainer.global_step==STEP
    assert len(evaluator.dl.dataset)==3879
    manager.model.requires_grad_(False)
    manager.model.eval()
    vocab=evaluator.vocab
    assert len(vocab)==len(set(vocab))==633
    assert g.use_stem and g.input_format=="text", "Source scorer must be in historical stem mode"
    synthetic_gate()

    original={"gold":0,**{k:0 for k in K}}
    rows,pool_rows=[],[]
    events=collections.Counter()
    orig_annotate=evaluator._get_annotations_for_batch
    sentence_index=0

    def observe(ret,batch):
        nonlocal sentence_index
        records=orig_annotate(ret,batch)
        raw=ret.extracted.matches.raw_ll
        count_prefix_hits(records,raw,vocab,g.min_word_length,K,original)
        for i,record in enumerate(records):
            slots={}
            for prediction in record.pred.segments:
                span,=prediction.single_segments
                start,end=int(span.start),int(span.end)
                if start in slots:
                    events["duplicate_native_starts"]+=1
                idx=end-start+1-g.min_word_length
                ids,vals,ties=rank_scores(raw[i,start,idx].rename(None))
                slots[start]=end,ids,vals,ties
            intervals=sorted((s,e) for s,(e,*_) in slots.items())
            events["overlapping_native_slots"]+=sum(e>=u for (_,e),(u,_) in zip(intervals,intervals[1:]))
            for k in K:
                events["candidate_slots_with_cutoff_tie_at_"+str(k)]+=sum(t[str(k)] for *_,t in slots.values())
            pool_rows.append({"sentence_index":sentence_index,
                "ranked_native_slots":[{"start":s,"end":e,"stem_ids":ids,"raw_ll":vals,"cutoff_tie":ties}
                    for s,(e,ids,vals,ties) in sorted(slots.items())]})
            for gold_index,gold in enumerate(record.gold.segments):
                ranks,hits=best_ranks(gold,slots,vocab)
                rows.append({"sentence_index":sentence_index,"gold_index":gold_index,
                    "gold_full_word":[int(gold.full_form_start),int(gold.full_form_end)],
                    "gold_stem_spans":[[int(s.start),int(s.end)] for s in gold.single_segments],
                    "gold_stems":sorted(map(str,gold.aligned_contents)),"ranks":ranks,
                    "matching_pairs":[{"rule":k,"pairs":v} for k,v in hits.items()]})
            sentence_index+=1
        return records

    with torch.no_grad(),patch.object(evaluator,"_get_annotations_for_batch",observe):
        upstream_top1_diagnostic=evaluator.evaluate("0_"+str(STEP))
    assert sentence_index==3879 and len(rows)==original["gold"]==N
    assert int(upstream_top1_diagnostic.prf_exact_content_total_correct.total)==N
    for key,value in manager.model.state_dict().items():
        assert torch.equal(value.cpu(),state["model"][key].cpu()),"Model changed: "+key
    results={rule:{} for rule in RULES}
    transitions={}
    for k in K:
        hits={rule:[0<r["ranks"][rule]<=k for r in rows] for rule in RULES}
        for rule,flags in hits.items():
            n=sum(flags)
            results[rule][str(k)]={"matches":n,"denominator":N,"accuracy":n/N}
        transitions[str(k)]={}
        for a,b in itertools.combinations(RULES,2):
            c=collections.Counter(f"{int(x)}->{int(y)}" for x,y in zip(hits[a],hits[b]))
            c={key:c[key] for key in ("0->0","0->1","1->0","1->1")}
            assert sum(c.values())==N and c["1->0"]==0
            transitions[str(k)][a+" to "+b]=c
    observed=tuple(results["prefix"][str(k)]["matches"] for k in K)
    gate=observed==tuple(original[k] for k in K)==EXPECTED_PREFIX and results["exact"]["10"]["matches"]==EXPECTED_EXACT_TOP10
    summary={"gate_pass":gate,"step":STEP,"profile":"400x1","denominator":N,"results":results,
        "transitions":transitions,"events":dict(events),"checkpoint":CHECKPOINT,
        "checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "historical_rule_source":SOURCE,"scope":"same native candidate pools on full corpus, transductive",
        "limitation":"Only the upstream acceptance predicate changes; this is not Luo et al.'s A@10 pipeline."}
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    if gate:
        for name,rs in [("occurrences.jsonl",rows),("native-candidates.jsonl",pool_rows)]:
            with (args.out/name).open("w",encoding="utf-8") as f:
                for row in rs:
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        (args.out/"vocabulary.json").write_text(json.dumps(list(map(str,vocab)),ensure_ascii=False)+"\n")
    print("HISTORICAL_SCORER_SUMMARY",json.dumps(summary,allow_nan=False),flush=True)
    manager.trainer.metric_writer.close()
    if not gate:
        raise SystemExit("Native A reproduction failed; diagnostic comparison not validated")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("sample","vocab","checkpoint","out"):
        ap.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    main(ap.parse_args())
