"""Audit pinned MIT batch objective and all reconstructed IPA entries before training.
No changes to the reference corpus; linguistic uncertainties are explicitly reported.
"""
import ast
import csv
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from dev_misc.trainlib.logger import create_logger
from xib.aligned_corpus.ipa_sequence import IpaSequence
from xib.aligned_corpus.transcriber import RuleBasedTranscriber
from rebuild_gothic_independent import strip_diacritics, PG_IPA, sha256

root, upstream, output = map(Path, sys.argv[1:])
create_logger(log_level="WARNING")
manifest = json.loads((root/"independent"/"provenance.json").read_text())
corpus = root/"independent"/"gothic-pgm.tsv"
vocab = root/"independent"/"pgm.stems"
assert sha256(corpus) == manifest["outputs"][corpus.name]
assert sha256(vocab) == manifest["outputs"][vocab.name]

# Verify original configuration inheritance and actual source of the reductions.
cfg = ast.parse((upstream/"xib/cfg.py").read_text())
classes = {x.name:x for x in cfg.body if isinstance(x,ast.ClassDef)}
def inherited(name,key):
    cls=classes[name]
    for item in cls.body:
        if isinstance(item,ast.AnnAssign) and isinstance(item.target,ast.Name) and item.target.id==key:
            return ast.literal_eval(item.value)
    for base in cls.bases:
        if isinstance(base,ast.Name) and base.id in classes:
            try: return inherited(base.id,key)
            except KeyError: pass
    raise KeyError(key)
assert inherited("FinalPgm","char_per_batch")==400
trainer=(upstream/"xib/training/trainer.py").read_text()
analyzer=(upstream/"xib/training/analyzer.py").read_text()
assert "add_argument('accum_gradients', default=1" in trainer
assert "loss_per_split = loss / g.accum_gradients" in trainer
assert "(metrics.posterior_spans.mean - self.er).clamp(max=0.0).abs()" in trainer
assert "Metric('bij_reg', bijective_reg, loss_weight)" in analyzer
assert "batch.lengths.sum()" in analyzer

# Deterministic numerical counterexample to exact equivalence, using the
# pinned reduction formula; not a measurement of the full neural gradient.
def gradient(split):
    theta=torch.tensor(0.4,dtype=torch.float64,requires_grad=True)
    weights=torch.tensor([60.,80.,90.,95.],dtype=torch.float64)
    rates=torch.tensor([0.2,0.6,0.8,0.95],dtype=torch.float64)
    r=theta*rates
    def objective(w,x):
        return 10*(0.25-(w*x).sum()/w.sum()).clamp_min(0)+100*(theta-1)**2/w.sum()
    loss=torch.stack([objective(weights[i:i+1],r[i:i+1]) for i in range(4)]).mean() if split else objective(weights,r)
    return {"loss":float(loss.detach()),"gradient":float(torch.autograd.grad(loss,theta)[0])}
native=gradient(False); micro=gradient(True)
assert abs(native["gradient"]-micro["gradient"])>1e-6

transcriber=RuleBasedTranscriber("got")
counts=Counter(); got_units=Counter(); pgm_units=Counter()
examples={}
@lru_cache(maxsize=None)
def parse(lang,ipa):
    seq=IpaSequence(lang,ipa)
    assert len(seq)>0
    _=seq.feature_matrix
    return tuple(str(u) for u in seq.units)
@lru_cache(maxsize=None)
def canonical(lang,raw):
    return "".join(parse(lang,raw))
def example(key,form,raw,stored):
    if len(examples.setdefault(key,[]))<20:
        examples[key].append({"form":form,"raw":raw,"stored":stored})
def check(lang,form,stored,kind):
    raw=transcriber._transcribe(form)[0].replace("q","kʷ") if lang=="got" else strip_diacritics(form).translate(PG_IPA)
    counts[kind+"_entries"]+=1
    units=parse(lang,stored)
    if canonical(lang,raw)!=stored:
        counts[kind+"_conversion_mismatch"]+=1
        example(kind+"_conversion_mismatch",form,raw,stored)
    if "ː" in raw and "ː" not in stored:
        counts[kind+"_length_removed"]+=1
    if lang=="pgm" and strip_diacritics(form)!=form:
        counts[kind+"_diacritics_removed"]+=1
    if lang=="got" and "q" in transcriber._transcribe(form)[0]:
        counts[kind+"_q_fallback"]+=1
    (got_units if lang=="got" else pgm_units).update(units)
    return units
def read_word(value):
    m=re.fullmatch(r"(got|pgm);([^;]+);\{(.+)\}",value)
    assert m, value
    return m.groups()
def read_stem(value):
    m=re.fullmatch(r"(got|pgm);(\d+)~(\d+)@([^:]+):\{(.+)\};(.+)",value)
    assert m, value
    lang,start,end,form,ipa,whole=m.groups()
    return lang,int(start),int(end),form,ipa,whole
seen_got=set()
with corpus.open(encoding="utf8",newline="") as f:
    for row in csv.DictReader(f,delimiter="\t"):
        counts["rows"]+=1
        lang,form,ipa=read_word(row["lost_token"])
        units=check(lang,form,ipa,"gothic_token")
        seen_got.add((form,ipa))
        for item in filter(None,row["lost_lemma"].split("|")):
            check(*read_word(item),"gothic_lemma")
        for item in filter(None,row["lost_stems"].split("|")):
            lang,start,end,stem,sipa,whole=read_stem(item)
            su=check(lang,stem,sipa,"gothic_stem")
            if start!=0 or not form.startswith(stem) or whole!=form or end!=len(stem)-1:
                counts["orthographic_span_mismatch"]+=1
                example("orthographic_span_mismatch",form,stem,sipa)
            if units[:len(su)]!=su:
                counts["contextual_ipa_prefix_mismatch"]+=1
                example("contextual_ipa_prefix_mismatch",form,ipa,sipa)
        for item in filter(None,row["known_stems"].split("|")):
            lang,start,end,stem,sipa,whole=read_stem(item)
            check(lang,stem,sipa,"pgm_gold_stem")
with vocab.open(encoding="utf8") as f:
    for line in f:
        lang,start,end,stem,ipa,whole=read_stem(line.strip())
        check(lang,stem,ipa,"pgm_vocab_stem")
assert counts["rows"]==47729 and counts["pgm_vocab_stem_entries"]==682
errors=sum(v for k,v in counts.items() if k.endswith("_conversion_mismatch"))+counts["orthographic_span_mismatch"]
report={"batch":{"native_config":[400,1],"previous_config":[100,4],"source_verified":True,
                 "synthetic_same_inputs_counterexample":{"native":native,"micro":micro},
                 "conclusion":"Not generally equivalent: character-normalized regularizer, unequal weights and nonlinear barrier."},
        "ipa":{"counts":dict(counts),"unique_gothic_token_forms":len(seen_got),
               "gothic_unit_inventory":dict(got_units),"pgm_unit_inventory":dict(pgm_units),
               "examples":examples,"structural_errors":errors,
               "limitations":["Original Ringe transcription unavailable.","Gothic q fallback, omitted length and Proto-Germanic broad mapping audited, not silently changed.","Contextual IPA stem-prefix discrepancies reported for linguistic review; no gold-guided correction."]}}
output.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf8")
print("NATIVE_IPA_AUDIT",json.dumps({"batch":report["batch"],"ipa_counts":dict(counts),"structural_errors":errors},ensure_ascii=False),flush=True)
assert errors==0,"IPA consistency gate failed; inspect audit before training."
