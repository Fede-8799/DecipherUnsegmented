"""Recompute coverage, exact ranks, recognition, probability and baselines on frozen dev scores."""
import csv
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from frozen_flow.score import evaluate
from prepare_dev import BLIND, DEV_LABELS

ARM = {"w000":"0", "w025":"0.25", "D":"0.5", "w075":"0.75", "A":"1"}
KS = (1, 5, 10)


def save(path, rows):
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def pjson(blob):
    return json.loads(blob.decode("utf-8"))


def score_row(arm, step, checkpoint, art, r):
    row = dict(arm=arm, step=step, checkpoint=checkpoint, artifact=art,
               n=r["full"]["lexical"]["n"], eligible=r["full"]["lexical"]["covered"], assigned=r["assigned"])
    for k in KS:
        for m in ("lexical","expected_edit"):
            hit = r["full"][m]["hits"]
            row[m + str(k)] = hit.get(k, hit.get(str(k)))
    row["global1"] = r["comparison_on_same_words"]["global_flow"]["hits"]
    row["assigned_lexical1"] = r["comparison_on_same_words"]["lexical"]["hits"]
    row["assigned_edit1"] = r["comparison_on_same_words"]["expected_edit"]["hits"]
    row["global_group_hits"] = r["global_ipa_alias_group_hits"]
    row["lexical_mrr10"] = r["full"]["lexical"]["mrr_at_10"]
    # JSON writers sort string keys lexicographically.
    null = r["full"]["lexical"]["random_spelling_order_expected_hits"]
    row["random_expected_hits10"] = null.get(10,null.get("10"))
    return row


def frozen(read, arm, art, labels, sample, vocab):
    m=pjson(read("freeze.json"))
    for name,digest in m["files"].items():
        assert hashlib.sha256(read(name)).hexdigest()==digest
    assert m["dev_sha256"] == BLIND["dev"] and m["seed"] == 74824
    axes=pjson(read("axes.json"))
    raw=np.load(io.BytesIO(read("raw.npy")), allow_pickle=False)
    words, forms, aliases=axes["words"], axes["forms"], axes["aliases"]
    assert words==sorted(labels) and len(set(map(tuple,forms)))==len(forms)
    expand=[s for group in aliases for s in group]
    assert len(expand)==len(set(expand)) and set(expand)==set(vocab)
    assert raw.shape==(len(words),len(forms))
    methods=pjson(read("predictions.json"))
    native=pjson(read("ranks.json"))["native"]
    prod=evaluate(methods,labels,46)
    row=score_row(arm,m["step"],m["checkpoint"],art,prod)
    inv={s:j for j,group in enumerate(aliases) for s in group}
    gold_idx=[sorted({inv[y] for y in labels[w]}) for w in words]
    eligible=[]; masses=[]; gold_ranks=[]; lengths=[]; best=[]; top_local=[]; ipa_ranks=[]
    alias_tied_rows=0; universe_gold=0; native_hits=Counter(); raw_hits=Counter()
    chart_lengths=np.array(list(map(len,forms))); mask=np.isfinite(raw)
    for i,w in enumerate(words):
        eligible_here=not bool(set(w)-sample)
        assert bool(mask[i].any())==eligible_here
        js=np.flatnonzero(mask[i])
        order=js[np.argsort(-raw[i,js],kind="stable")]
        ranked=[s for j in order for s in aliases[j]]
        assert ranked==methods["lexical"][w]
        if native[w]:
            assert native[w]==ranked[:10]
            for k in KS: native_hits[k]+=int(bool(set(native[w][:k]) & set(labels[w])))
        if not eligible_here: continue
        overlap=set(labels[w]).intersection(ranked)
        universe_gold+=int(bool(overlap))
        rank=next((i+1 for i,y in enumerate(ranked) if y in labels[w]),len(ranked)+1)
        for k in KS: raw_hits[k]+=int(rank<=k)
        prob=np.zeros(len(forms)); z=np.exp(raw[i,js]-raw[i,js].max()); prob[js]=z/z.sum()
        assert abs(prob.sum()-1)<1e-12
        gidx=gold_idx[i]
        rank_ipa=np.empty(len(forms),dtype=int);rank_ipa[:]=len(forms)+1;rank_ipa[order]=np.arange(1,len(order)+1)
        ipa_ranks.append(rank_ipa)
        top_local.append(prob.max());masses.append(prob[gidx].sum());gold_ranks.append(rank)
        lengths.append(min(chart_lengths[gidx]));best.append(chart_lengths[order[0]])
        alias_tied_rows+=int(len(js)>1 and raw[i,order[0]]==raw[i,order[1]])
        eligible.append(i)
    assert [raw_hits[k] for k in KS]==[row["lexical"+str(k)] for k in KS]
    # Null permutes query-score rows within source length to retain the length signal.
    rng=np.random.RandomState(447); n=len(eligible); ranks=np.empty((n,n),dtype=float)
    for a,rs in enumerate(ipa_ranks):
        for b,i in enumerate(eligible): ranks[a,b]=np.min(rs[gold_idx[i]])
    groups=[np.flatnonzero(np.array([len(words[i]) for i in eligible])==k) for k in set(len(words[i]) for i in eligible)]
    null_ranks=[]
    for _ in range(399):
        shuffled=np.arange(n)
        for g in groups: shuffled[g]=rng.permutation(g)
        null_ranks.append(ranks[shuffled,np.arange(n)].mean())
    f=dict(arm=arm,step=m["step"],archive=art,n=len(words),eligible=n,has_gold_in_lexicon=len(labels),
           reachable_gold=universe_gold,native_recognized=sum(bool(x) for x in native.values()),
           native_hit1=native_hits[1],native_hit5=native_hits[5],native_hit10=native_hits[10],
           mean_gold_p=np.mean(masses),median_gold_p=np.median(masses),
           mean_top1_p=np.mean(top_local),median_rank=np.median(gold_ranks),
           mean_ipa_rank=ranks.diagonal().mean(),length_permuted_mean_ipa_rank=np.mean(null_ranks),
           length_permuted_q025=np.percentile(null_ranks,2.5),length_permuted_q975=np.percentile(null_ranks,97.5),
           median_top1_length=np.median(best),median_shortest_gold_length=np.median(lengths),
           mean_top1_length=np.mean(best),mean_shortest_gold_length=np.mean(lengths),
           distinct_top1=m["summary"]["distinct_lexical_top1"],top1_tie_rows=alias_tied_rows,
           changed_edit=m["summary"]["edit_changed_top1"],same_lexical_assigned=m["summary"]["assigned_same_lexical"])
    return row,f


def main(root,out):
    gpath=root/"dev-labels.json"
    assert hashlib.sha256(gpath.read_bytes()).hexdigest()==DEV_LABELS
    gold=pjson(gpath.read_bytes()); sample=set("".join(pjson((root/"sample10/train.json").read_bytes())))
    vocab=pjson((root/"candidate_vocabulary.json").read_bytes())
    rows={}; detail=[]; files=[]; cross=[]
    for listing in sorted((root/"sources").glob("artifacts-*.json")):
        run=listing.stem.split("-")[-1]
        if not run.isdigit(): continue
        for a in json.loads(listing.read_text()):
            p=root/"artifacts"/(str(a["id"])+".zip")
            if not p.exists(): continue
            assert "sha256:"+hashlib.sha256(p.read_bytes()).hexdigest()==a["digest"]
            files.append(dict(run=run,artifact=a["id"],name=a["name"],sha256=a["digest"][7:]))
            name=a["name"]
            if not name.startswith(("scored-","frozen-","milestone-")) or run=="46861691124":continue
            with zipfile.ZipFile(p) as z:
                if name.startswith("scored-"):
                    v=pjson(z.read("result.json"))
                    arm=name.split("-")[1]; key=(arm,v["step"])
                    own=v["decisions"][str(float(ARM[arm]))]
                    r=score_row(arm,v["step"],v["checkpoint"],a["id"],own)
                    for decision,res in v["decisions"].items():
                        other=score_row(arm,v["step"],v["checkpoint"],a["id"],res)
                        assert all(other["lexical"+str(k)]==r["lexical"+str(k)] for k in KS)
                        cross.append(dict(arm=arm,step=v["step"],decision=decision,
                                          edit1=other["expected_edit1"],edit5=other["expected_edit5"],
                                          edit10=other["expected_edit10"],global1=other["global1"]))
                else:
                    arm="lag1" if name.startswith("milestone") else name.split("-")[1]
                    r,f=frozen(z.read,arm,a["id"],gold,sample,vocab);key=(arm,r["step"]);detail.append(f)
            if key in rows:
                assert all(r[k]==rows[key][k] for k in r if k!="artifact")
            if key not in rows or name.startswith("scored-"): rows[key]=r
    for p in (root/"milestone-2650",):
        if (p/"freeze.json").exists():
            r,f=frozen(lambda name:(p/name).read_bytes(),"lag1","local@15853859688",gold,sample,vocab)
            rows["lag1",r["step"]]=r;detail.append(f)
    save(out/"metrics.csv",[rows[k] for k in sorted(rows)])
    save(out/"frozen_analysis.csv",sorted(detail,key=lambda v:(v["arm"],v["step"])))
    save(out/"decoder_cross.csv",sorted(cross,key=lambda v:(v["arm"],v["step"],v["decision"])))
    save(out/"artifacts.csv",sorted(files,key=lambda r:(r["run"],r["name"])))
    train=pjson((root/"train.json").read_bytes());samp=pjson((root/"sample10/train.json").read_bytes())
    freq=Counter("".join(samp));rng=random.Random(741);counts=[]
    for _ in range(1000):
        cs=set("".join(rng.sample(train,74)))
        counts.append(sum(set(w)<=cs for w in gold))
    corpus=dict(train_types=len(train),sample_types=len(samp),sample_tokens=sum(freq.values()),
                sample_signs=len(freq),singleton_signs=sum(v==1 for v in freq.values()),
                train_signs=len(set("".join(train))),dev_signs=len(set("".join(gold))),
                dev_oov_signs=len(set("".join(gold))-set(freq)),dev_eligible_sample=sum(set(w)<=set(freq) for w in gold),
                dev_eligible_all=sum(set(w)<=set("".join(train)) for w in gold),
                random_74_eligible_quantiles=np.percentile(counts,[2.5,50,97.5]).tolist(),
                candidate_spellings=len(vocab),gold_spellings=len({y for ys in gold.values() for y in ys}),
                multigold_rows=sum(len(x)>1 for x in gold.values()))
    (out/"corpus.json").write_text(json.dumps(corpus,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
