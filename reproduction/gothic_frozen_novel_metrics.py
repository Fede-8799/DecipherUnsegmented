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
    recorded = saved["evaluations"]["0_"+str(args.step)]
    for field, expected in (("prefix_top_k_diagnostic", {2600:(2827,2946,2982),2800:(2489,2719,2850),3000:EXPECTED_A}[args.step]), ("blind_span_top_k", {2600:(2969,3608,4156),2800:(2708,3415,4007),3000:EXPECTED_C}[args.step])):
        assert tuple(recorded[field][f"A@{k}"]["matches"] for k in K) == expected
        assert all(recorded[field][f"A@{k}"]["eligible_gold"] == N for k in K)
    print("FROZEN_CHECKPOINT_GATE_PASS", args.profile, args.step, run, commit, blob, flush=True)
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

    import csv
    from xib.aligned_corpus.corpus import AlignedCorpus
    from xib.aligned_corpus.dataset import AlignedDataset
    from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
    def read_text(path):
        with path.open(encoding="utf8") as f:
            return [r["lost_token"].split(";")[1] for r in csv.DictReader(f,delimiter="\t")]
    train=read_text(args.blind/"biblical_blind.tsv")
    test=read_text(args.blind/"skeireins_blind.tsv")
    info=json.loads((args.blind/"manifest.json").read_text())
    assert len(train)==3879 and len(test)==44 and info["orthographic_and_IPA_overlap_checked"]
    assert not set(train)&set(test)
    # Fixed, unique contiguous orthographic spans never observed even as substrings of the original input.
    # No gold boundaries, candidate labels, or trained score used to select spans.
    minlen,maxlen=g.min_word_length,g.max_word_length
    novel=[]
    for length in range(minlen,maxlen+1):
        seen={t[i:i+length] for t in train for i in range(len(t)-length+1)}
        chosen=set()
        for j,t in enumerate(test):
            for i in range(len(t)-length+1):
                s=t[i:i+length]
                if s not in seen and s not in chosen:
                    chosen.add(s);novel.append((j,i,length,s))
    novel.sort()
    assert len(novel)>0
    rows={j:[] for j in range(len(test))}
    for ix,(j,i,n,s) in enumerate(novel):rows[j].append((ix,i,n))
    ds=AlignedDataset(AlignedCorpus.from_tsv("got","pgm",str(args.blind/"skeireins_blind.tsv")))
    assert len(ds)==44
    ev=manager.evaluator;model=manager.model
    result=np.full((len(novel),633),np.nan,np.float32)
    alignment=None
    with torch.no_grad():
        for j,t in enumerate(test):
            if not rows[j]:continue
            batch=collate_aligned_dataset_items([ds[j]]).cuda()
            actual=str(batch.sentences[0].to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=False).content)
            assert actual==t
            ret=model(batch)
            raw=ret.extracted.matches.raw_ll.rename(None).cpu()
            viable=ret.extracted.viable_spans.viable.rename(None).cpu()
            if alignment is None:
                al=ret.costs.alignment
                alignment={"matrices":{d:getattr(al,d).rename(None).cpu().tolist() for d in ("known2lost","lost2known") if getattr(al,d,None) is not None},
                 "lost_units":[str(x) for x in ev.dl.dataset.corpus.char_sets["got"].id2unit],
                 "known_units":[str(x) for x in model.vocab.char_set.id2unit]}
            for k,start,n in rows[j]:
                if not viable[0,start,n-minlen]:continue
                s=raw[0,start,n-minlen,:];good=torch.isfinite(s)&(s>-9999)
                result[k]=s.masked_fill(~good,float("nan")).numpy()
    assert alignment is not None
    assert all(torch.equal(x.rename(None).cpu(),state["model"][k].cpu()) for k,x in model.state_dict().items())
    np.savez_compressed(args.out/"scores.npz",scores=result)
    (args.out/"spans.json").write_text(json.dumps(novel,ensure_ascii=False))
    (args.out/"vocab.json").write_text(json.dumps(list(map(str,ev.vocab)),ensure_ascii=False))
    (args.out/"alignment.json").write_text(json.dumps(alignment,ensure_ascii=False))
    (args.out/"manifest.json").write_text(json.dumps(info,sort_keys=True))
    print("FROZEN_NOVEL_METRICS_EXPORT",args.step,len(novel),int(np.isfinite(result).any(1).sum()),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("sample","vocab","checkpoint","wulfila","out","blind"):
        p.add_argument("--"+opt,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--profile",required=True,choices=("400x1",))
    p.add_argument("--step",required=True,choices=(2600,2800,3000),type=int)
    main(p.parse_args())
