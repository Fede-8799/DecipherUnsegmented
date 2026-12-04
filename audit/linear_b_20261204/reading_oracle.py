"""Linguistic oracle on authorized DEV only. Sealed test and training pairs are never read."""
import ast
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from prepare_dev import DEV_LABELS


def measure(dist, correct):
    stable={k:0 for k in (1,5,10)}
    expected={k:0.0 for k in stable}
    from math import comb
    for row,refs in zip(dist,correct):
        order=np.argsort(row,kind="stable")
        good=set(refs)
        for k in stable:
            stable[k]+=int(any(int(j) in good for j in order[:k]))
            boundary=row[order[k-1]]; before=np.flatnonzero(row<boundary)
            if good.intersection(before): expected[k]+=1; continue
            peers=np.flatnonzero(row==boundary); n=len(peers); m=len(good.intersection(peers))
            take=k-len(before)
            expected[k]+=1-comb(n-m,take)/comb(n,take)
    return dict(n=len(correct),hits=stable,tie_expected_hits=expected)


def main(root,original,out):
    raw=(root/"dev-labels.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DEV_LABELS
    labels=json.loads(raw)
    assert subprocess.check_output(["git","-C",str(original),"rev-parse","HEAD"]).decode().strip()=="480bad2487820e3737fecfdd108214efa769e34b"
    buf=subprocess.check_output(["git","-C",str(original),"show","HEAD:notebooks/Linear_b_simplified.ipynb"])
    src=next("".join(cell["source"]) for cell in json.loads(buf)["cells"] if cell["source"] and cell["source"][0].startswith("linb2syl ="))
    official=ast.literal_eval(src.split("=",1)[1].strip())
    with zipfile.ZipFile(root/"artifacts/15849499321.zip") as z:
        a=json.loads(z.read("axes.json"))
    all_words=a["words"]
    chars=sorted(set("".join(all_words)))
    readings={c:unicodedata.name(c).split()[-1].lower() for c in chars}
    agree=sum(official.get(c)==readings[c] for c in chars)
    # Plain V, CV and longer unambiguous readings. Exclude readings with an index.
    usable={g for g,r in readings.items() if re.fullmatch("[a-z]+",r) and official.get(g)==r}
    words=[w for w in all_words if set(w)<=usable]
    vocabulary=sorted((s,form) for form,group in zip(a["forms"],a["aliases"]) for s in group)
    ipa=[f for s,f in vocabulary];idx={s:i for i,(s,f) in enumerate(vocabulary)}
    correct=[[idx[y] for y in labels[w]] for w in words]
    sign_table={g:tuple("ɑ" if c=="a" else c for c in readings[g]) for g in usable}
    lens=np.array(list(map(len,ipa)))
    def distance(table):
        spelled=[tuple(u for c in w for u in table[c]) for w in words]
        ed=process.cdist(spelled,ipa,scorer=Levenshtein.distance,dtype=np.float64)
        return ed/np.maximum(np.array(list(map(len,spelled)))[:,None],lens)
    actual=distance(sign_table); supplied=measure(actual,correct)
    # Null keeps lengths and the set of phonetic readings within each length.
    rng=np.random.RandomState(418); null=[]
    for _ in range(39):
        mixed={}
        for length in sorted({len(v) for v in sign_table.values()}):
            keys=sorted(g for g,s in sign_table.items() if len(s)==length)
            for g,other in zip(keys,rng.permutation(keys)):mixed[g]=sign_table[other]
        null.append(measure(distance(mixed),correct)["tie_expected_hits"][10])
    train_chars=set("".join(json.loads((root/"sample10/train.json").read_text())))
    seen=[i for i,w in enumerate(words) if set(w)<=train_chars]
    res=dict(dev_signs=len(chars),mit_unicode_exact=agree,usable_signs=len(usable),dev_words=len(all_words),
             evaluable=len(words),all_evaluable=supplied,
             also_eligible_model=measure(actual[seen],[correct[i] for i in seen]),permuted_top10_mean_hits=np.mean(null),
             permuted_top10_quantile_hits=np.percentile(null,[2.5,97.5]).tolist(),
             disagreement=[dict(code="U+%05X"%ord(c),mit=official.get(c),unicode=readings[c])
                           for c in chars if official.get(c)!=readings[c]])
    out.write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
