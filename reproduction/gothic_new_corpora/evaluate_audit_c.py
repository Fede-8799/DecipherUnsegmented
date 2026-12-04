"""Frozen blind Audit C on the fixed native reference; no gold training."""
import argparse, hashlib, json, os, sys
from pathlib import Path
from unittest.mock import patch
import torch
from dev_misc.arglib import set_argument
from xib.aligned_corpus.char_set import CharSetFactory
from xib.aligned_corpus.corpus import Stem
from run_gothic_full_native import (ExtractManager, LogTensor, initiate, parse_args,
    patch_named_tensors, reg, register_tensor_cls, set_random_seeds, g, count_prefix_hits)
from gothic_span_pilot_eval import observe_blind_c

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    assert sha(a.corpus) == "8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
    assert sha(a.vocab) == "cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"
    state = torch.load(a.checkpoint, map_location="cpu")
    assert state["inputs"]["vocab_sha256"] == sha(a.vocab)
    assert state["inputs"]["training_label_rows"] == 0
    assert state["seed"] == 83017 and state["threads"] == 4
    step = state["step"]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg","FinalPgm","--data_path",str(a.corpus),
        "--vocab_path",str(a.vocab),"--log_dir",str(a.out),
        "--char_per_batch","400","--accum_gradients","1","--eval_interval","100",
        "--check_interval","100","--no_save_alignment","--bij_reg_hyper",
        str(state["bij_hyper"]),"--random_seed","83017"]
    initiate(reg,logger=True,log_dir=True,log_level=True,gpus=True,random_seed=True,commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(83017)
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    forms=[Stem.from_saved_string(x).full_form for x in a.vocab.read_text(encoding="utf-8").splitlines()]
    CharSetFactory().get_char_set(forms,"pgm",False)
    manager=ExtractManager()
    trainer=manager.trainer
    assert len(manager.model.vocab)==633 and len(manager.evaluator.dl.dataset)==3879
    trainer.model.load_state_dict(state["model"],strict=True)
    for name,value in state["schedule"].items():
        setattr(trainer,name,value)
    for name,value in state["counters"].items():
        trainer.tracker[name]._pbar.count=value
    set_argument("bij_reg_hyper",state["bij_hyper"],_force=True)
    trainer.model.eval()
    counts={"gold":0,1:0,5:0,10:0}
    blind=dict(counts)
    annotate=manager.evaluator._get_annotations_for_batch
    def observe(ret,batch):
        records=annotate(ret,batch)
        count_prefix_hits(records,ret.extracted.matches.raw_ll,manager.evaluator.vocab,g.min_word_length,(1,5,10),counts)
        observe_blind_c(records,ret,batch,manager.evaluator.vocab,g.min_word_length,blind)
        return records
    with torch.no_grad(),patch.object(manager.evaluator,"_get_annotations_for_batch",observe):
        metrics=trainer.evaluate()
    assert counts["gold"] == blind["gold"] == int(metrics.prf_exact_content_total_correct.total) == 7066
    def summarize(c):
        assert 0 <= c[1] <= c[5] <= c[10] <= c["gold"]
        return {f"A@{k}":{"matches":c[k],"eligible_gold":c["gold"],"accuracy":c[k]/c["gold"]} for k in (1,5,10)}
    result={"step":step,"training":state["inputs"],"evaluation_scope":"fixed native gold benchmark; text overlap possible; not independent heldout",
        "benchmark_sha256":sha(a.corpus),"vocabulary_sha256":sha(a.vocab),
        "native":summarize(counts),"C":summarize(blind)}
    trainer.metric_writer.close()
    a.report.write_text(json.dumps(result,sort_keys=True)+"\n")
    print("ALTERNATE_AUDIT_C",json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("corpus","vocab","checkpoint","out","report"):
        p.add_argument(k,type=lambda x:Path(x).resolve())
    main(p.parse_args())
