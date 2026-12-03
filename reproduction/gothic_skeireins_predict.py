"""Blind frozen Skeireins inference, plus separate matched Biblical scoring gate."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from run_gothic_full_native import (count_prefix_hits,initiate,reg,patch_named_tensors,
    register_tensor_cls,LogTensor,parse_args,show_args,set_random_seeds,g,ExtractManager)
from gothic_frozen_global_diagnostics import top_pairs, K
from gothic_skeireins_safe_weights import CKPT_SHA,SCHEDULE_KEYS,COUNTER_KEYS
NATIVE=(2317,2863,2896)
STATE_EXPECTED="fresh_full_scheduled_100_10_native_400x1_v1"

def apply_archived_globals(manager, archived, cfg):
    assert archived["checkpoint_sha256"]==CKPT_SHA
    schedule,counters=archived["schedule"],archived["counters"]
    assert set(schedule)==set(SCHEDULE_KEYS) and set(counters)==set(COUNTER_KEYS)
    assert counters["total_step"]==2600
    # Pinned run initializes from 0.2 and multiplies by exp((log(end)-log(init))/n);
    # equal endpoints make it constant. The archived scalar, not the config, is restored.
    assert cfg["anneal_temperature"] and schedule["temperature"]==cfg["init_temperature"]==cfg["end_temperature"]
    for k in SCHEDULE_KEYS:
        setattr(manager.trainer,k,schedule[k])
    for k in COUNTER_KEYS:
        manager.trainer.tracker[k]._pbar.count=counters[k]
    assert manager.trainer.global_step==2600
    for k in ("temperature","global_baseline","ins_del_cost","context_weight"):
        assert getattr(manager.model,k)==schedule[k], k
    assert manager.evaluator.global_baseline==schedule["global_baseline"]
    print("CANONICAL_EVAL_SCHEDULE_PASS",json.dumps({"step":2600,**schedule},sort_keys=True),flush=True)
    return schedule

def begin(args, path):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.argv[1:]=["--cfg","FinalPgm","--data_path",str(path),"--vocab_path",str(args.vocab),
        "--log_dir",str(args.tmp / ("log-"+args.mode)),"--char_per_batch","400","--accum_gradients","1",
        "--eval_interval","100","--check_interval","100","--no_save_alignment","--bij_reg_hyper","10","--random_seed","74823"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    assert g.input_format=="text" and g.use_stem and g.inference_mode=="old" and g.span_candidates=="all"
    assert not (g.segmented or g.use_oracle or g.use_full_oracle or g.use_vc_oracle)
    saved=json.loads(args.status.read_text())
    assert saved["completed_steps"]==2600 and saved["variant"]==STATE_EXPECTED
    ignore={"data_path","vocab_path","log_dir"}
    conf=json.loads(json.dumps(g.as_dict(),default=str))
    assert {k:v for k,v in conf.items() if k not in ignore}=={
        k:v for k,v in saved["configuration"].items() if k not in ignore}
    from xib.aligned_corpus.char_set import CharSetFactory
    if args.mode=="blind":
        CharSetFactory().get_char_set(["a"],"pgm",False)
    manager=ExtractManager()
    with np.load(args.weights,allow_pickle=False) as box:
        state={k:torch.from_numpy(box[k].copy()) for k in box.files}
    manager.model.load_state_dict(state,strict=True)
    assert g.cut_off is None
    apply_archived_globals(manager,json.loads(args.weights.with_suffix(".eval.json").read_text()),saved["configuration"])
    manager.model.requires_grad_(False)
    manager.model.eval()
    assert len(manager.evaluator.vocab)==633
    return manager,state

def unchanged(manager,state):
    assert all(torch.equal(v.rename(None).cpu(),state[k].cpu()) for k,v in manager.model.state_dict().items())
    manager.trainer.metric_writer.close()

def control(args):
    manager,state=begin(args,args.corpus)
    ev=manager.evaluator
    assert len(ev.dl.dataset)==3879
    orig=ev._get_annotations_for_batch
    observed={"gold":0,**{k:0 for k in K}}
    def observe(ret,batch):
        records=orig(ret,batch)
        count_prefix_hits(records,ret.extracted.matches.raw_ll,ev.vocab,g.min_word_length,K,observed)
        return records
    with torch.no_grad(),patch.object(ev,"_get_annotations_for_batch",observe):
        ev.evaluate("0_2600")
    got=tuple(observed[k] for k in K)
    assert observed["gold"]==7066 and got==NATIVE, observed
    unchanged(manager,state)
    print("BIBLICAL_NATIVE_GATE_PASS",observed,flush=True)

def blind(args):
    from xib.aligned_corpus.corpus import AlignedCorpus
    from xib.aligned_corpus.dataset import AlignedDataset
    from xib.aligned_corpus.data_loader import collate_aligned_dataset_items
    from xib.batch import BatchSampler
    def verify(path):
        with path.open(encoding="utf8",newline="") as f:
            for i,r in enumerate(csv.DictReader(f,delimiter="\t")):
                assert r["sentence_idx"]==str(i) and r["word_idx"]=="0"
                assert all(v=="" for k,v in r.items() if k not in {"sentence_idx","word_idx","lost_token"})
    for p in (args.tmp/"biblical_blind.tsv",args.tmp/"skeireins_blind.tsv"): verify(p)
    info=json.loads((args.tmp/"manifest.json").read_text())
    manager,state=begin(args,args.tmp/"biblical_blind.tsv")
    ev=manager.evaluator
    ds=AlignedDataset(AlignedCorpus.from_tsv("got","pgm",str(args.tmp/"skeireins_blind.tsv")))
    assert len(ds.data)==len(info["blind_chunks"])
    charset=set(ev.dl.dataset.corpus.char_sets["got"].unit2id)
    vals=ev.vocab
    lengths=torch.tensor([len(v) for v in vals],dtype=torch.float32)
    supported=[]
    for i,sent in enumerate(ds.data):
        txt=str(sent.to_unsegmented(is_lost_ipa=False,is_known_ipa=True,annotated=False).content)
        assert not set(txt)-charset
        assert hashlib.sha256(txt.encode()).hexdigest()==info["blind_chunks"][i]["text_sha256"]
        supported.append(i)
    sampler=BatchSampler([str(ds.data[i]) for i in supported],[ds.data[i].length for i in supported],shuffle=False,training=False)
    out={}; emitted={arm:{k:0 for k in K} for arm in ("A","G")}
    for group in sampler.idx_batches:
        idx=[supported[int(x)] for x in group]
        with torch.no_grad():
            batch=collate_aligned_dataset_items([ds[x] for x in idx]).cuda()
            ret=manager.model(batch)
            records=ev._get_annotations_for_batch(ret,batch)
            raw=ret.extracted.matches.raw_ll.rename(None).cpu()
            viable=ret.extracted.viable_spans.viable.rename(None).cpu()
            for j,(i,record) in enumerate(zip(idx,records)):
                assert not record.gold.segments
                assert i not in out
                entry={"A":[],"G":[]}
                for prediction in record.pred.segments:
                    span,=prediction.single_segments
                    s,e=int(span.start),int(span.end)
                    native=e-s+1-g.min_word_length
                    n=info["blind_chunks"][i]["chars"]
                    possible=[z for z in range(raw.shape[2]) if s+z+g.min_word_length<=n and viable[j,s,z]]
                    assert native in possible
                    a,_=top_pairs(raw[j],lengths,g.min_word_length,s,[native],False)
                    gg,_=top_pairs(raw[j],lengths,g.min_word_length,s,possible,False)
                    assert len(a)==len(gg), "Unbalanced lexical candidate budget"
                    for arm,pairs in (("A",a),("G",gg)):
                        entry[arm].append({"anchor":s,"pairs":pairs})
                        for k in K: emitted[arm][k]+=min(len(pairs),k)
                out[i]=entry
    assert len(out)==len(info["blind_chunks"]) and emitted["A"]==emitted["G"]
    unchanged(manager,state)
    report={"scope":"blind unscored restricted-vocabulary transfer; labels unavailable to predictor",
        "checkpoint_step":2600,"no_model_selection":True,"results_are_rankings_not_scores":True,
        "vocabulary_ids":"integer indexes into candidate_stems in the same output",
        "planned_protocol":{"primary":"exact start and end + attested aligned PG stem; A vs G",
                            "secondary":"legacy prefix", "report_OOV":True},
        "emitted_candidates":emitted,"candidate_stems":list(map(str,vals)),"blind_rankings":out}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"blind_rankings.json").write_text(json.dumps(report,sort_keys=True)+"\n")
    (args.out/"blind_manifest.json").write_text(json.dumps(info,sort_keys=True)+"\n")
    print("SKEIREINS_BLIND_PREDICTIONS_READY",json.dumps({"chunks":len(out),"emitted":emitted,"scored":False}),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("control","blind"))
    for k in ("tmp","corpus","vocab","weights","status","out"):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    (control if a.mode=="control" else blind)(a)
