"""Trace the original blind Audit C and compare unlabeled candidate predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from rank import CORPUS, VOCAB, digest


HELDOUT = "2a612c2d72bcce9f76045fd802b2398ea189a214c08ff58f8260f6ab8b7c544d"


def frozen(a):
    from dev_misc.arglib import g, parse_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from dev_misc.trainlib import set_random_seeds
    from gothic_span_pilot_eval import observe_blind_c, top_pairs
    from xib.aligned_corpus.data_loader import AlignedDataLoader, AlignedDatasetFactory, AlignedTextBatch
    from xib.cfg import reg
    from xib.model.log_tensor import LogTensor
    from xib.training.manager import ExtractManager

    assert digest(a.corpus) == CORPUS and digest(a.vocab) == VOCAB
    if a.heldout:
        assert digest(a.heldout) == HELDOUT
    state = torch.load(a.checkpoint, map_location="cpu")
    assert state["step"] == 4200 and state["summary"]["fresh_replication"]["seed"] == 83017
    assert state["summary"]["configuration"]["optim_cls"] == "sgd"
    assert state["manifest"]["train_sha256"] == CORPUS and state["manifest"]["vocabulary_sha256"] == VOCAB
    sys.argv[1:] = ["--cfg","FinalPgm","--data_path",str(a.corpus),"--vocab_path",str(a.vocab),
                    "--log_dir",str(a.output.with_suffix(".logdir")),"--char_per_batch","400",
                    "--accum_gradients","1","--eval_interval","100","--check_interval","100",
                    "--no_save_alignment","--bij_reg_hyper","10","--random_seed","83017","--num_steps","10000"]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    m = ExtractManager()
    assert len(m.model.vocab) == 633 and not g.segmented and g.span_candidates == "all"
    m.model.load_state_dict(state["model"], strict=True)
    for k,v in state["schedule"].items():
        setattr(m.trainer,k,v)
    for k,v in state["counters"].items():
        m.trainer.tracker[k]._pbar.count=v
    if a.heldout:
        saved_chars=AlignedTextBatch.lost_char_set
        factory=AlignedDatasetFactory()
        ds=factory.get_dataset(g.lost_lang,g.known_lang,a.heldout)
        m.evaluator.dl=AlignedDataLoader(ds,m.evaluator.dl.task)
        AlignedTextBatch.lost_char_set=saved_chars
        assert len(ds)==44
    else:
        m.evaluator.dl.batch_sampler.idx_batches=state["eval_batches"]
    m.model.eval()
    original=m.evaluator._get_annotations_for_batch
    counts={"gold":0,1:0,5:0,10:0}
    predictions=[]
    def collect(ret,batch):
        records=original(ret,batch)
        observe_blind_c(records,ret,batch,m.evaluator.vocab,g.min_word_length,counts)
        raw=ret.extracted.matches.raw_ll.rename(None).cpu()
        viable=ret.extracted.viable_spans.viable.rename(None).cpu()
        for i,record in enumerate(records):
            n=int(batch.lengths[i].item())
            sequence=batch.unit_id_seqs[i,:n].rename(None).cpu().tolist()
            key=hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
            starts=sorted({span.start+delta for prediction in record.pred.segments
                           for span in prediction.single_segments for delta in (-1,0,1)
                           if 0<=span.start+delta<n})
            choices={}
            for start in starts:
                lens=[j for j in range(raw.shape[2]) if start+j+g.min_word_length<=n and bool(viable[i,start,j])]
                if lens:
                    choices[int(start)]=[tuple(map(int,pair)) for pair in top_pairs(raw[i],None,g.min_word_length,start,lens,False)[0]]
            native_spans=[(int(span.start),int(span.end)) for prediction in record.pred.segments for span in prediction.single_segments]
            predictions.append({"id":key,"native_spans":native_spans,"candidates":choices})
        return records
    with patch.object(m.evaluator,"_get_annotations_for_batch",collect), torch.no_grad():
        m.evaluator._evaluate_core("0_4200")
    assert counts["gold"] == (68 if a.heldout else 7066)
    a.output.write_text(json.dumps({"step":4200,"scope":"skeireins" if a.heldout else "training",
                                    "audit_c":counts,"predictions":predictions},separators=(",",":"))+"\n")


def agreement(root):
    serial, replica=[json.loads((root/f"{side}.json").read_text()) for side in ("serial","replica")]
    assert serial["step"]==replica["step"]==4200 and serial["scope"]==replica["scope"]
    a,b=(x["predictions"] for x in (serial,replica))
    assert [x["id"] for x in a]==[x["id"] for x in b], "Evaluation sequence order or split changed"
    counts=dict(sequences=len(a),native_exact=0,candidate_lists_exact=0,
                shared_candidate_starts=0,top1_exact=0,only_serial_starts=0,only_replica_starts=0)
    for left,right in zip(a,b):
        counts["native_exact"]+=int(left["native_spans"]==right["native_spans"])
        u,v=left["candidates"],right["candidates"]
        counts["candidate_lists_exact"]+=int(u==v)
        common=set(u)&set(v)
        counts["shared_candidate_starts"]+=len(common)
        counts["only_serial_starts"]+=len(u.keys()-v.keys())
        counts["only_replica_starts"]+=len(v.keys()-u.keys())
        counts["top1_exact"]+=sum(int(u[key][:1]==v[key][:1]) for key in common)
    (root/"prediction-agreement.json").write_text(json.dumps({"step":4200,"scope":serial["scope"],
        "serial_audit":serial["audit_c"],"replica_audit":replica["audit_c"],"agreement":counts},indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","corpus","vocab","output","heldout","agreement"):
        parser.add_argument("--"+name,type=lambda value:Path(value).resolve())
    args=parser.parse_args()
    if args.agreement:
        agreement(args.agreement)
    else:
        frozen(args)
