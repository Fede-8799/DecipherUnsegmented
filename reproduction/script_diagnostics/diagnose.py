"""Offline sign-level diagnostics. No training, model changes, or decipherment.

Input is a neutral occurrence export from a future validated engine. The
diagnostic never infers a reading from a sign ID, image label or spelling.
Python standard library only.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


def entropy(counts):
    n = sum(counts.values())
    return -sum((v/n)*math.log2(v/n) for v in counts.values() if v) if n else None


def ratio(n,d):
    return n/d if d else None


def checked_rate(value):
    if value is None:
        return None
    if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected rate in [0,1]")
    return float(value)


def grouped_test(differences):
    """Two-sided exact sign test on independent artifact-level means.
    Zero differences are ties, not observations in the binomial test.
    """
    pos = sum(x > 1e-12 for x in differences)
    neg = sum(x < -1e-12 for x in differences)
    n = pos+neg
    p = min(1.,2*sum(math.comb(n,k) for k in range(min(pos,neg)+1))/2**n) if n else 1.
    return dict(groups=len(differences), positive=pos, negative=neg,
                ties=len(differences)-n,p=p,
                median_delta=statistics.median(differences) if differences else None)


def holm(tests):
    ordered = sorted(tests,key=lambda x:x["p"])
    prev=0.
    for i,t in enumerate(ordered):
        prev=max(prev,min(1.,(len(ordered)-i)*t["p"]))
        t["holm_p"]=prev


def diagnose(corpus,runs,min_groups=10,min_seeds=3):
    occurrences={}
    group_splits={}
    for row in corpus:
        ident, group, split = row["id"],row["group"],row["split"]
        if split not in ("train","dev","test") or group_splits.setdefault(group,split)!=split:
            raise ValueError("Artifact group split leakage")
        signs=row["signs"]
        if not isinstance(signs,list) or not signs or not all(isinstance(s,str) and s for s in signs):
            raise ValueError("Invalid sign sequence")
        for i,s in enumerate(signs):
            k=(ident,i)
            if k in occurrences:
                raise ValueError("Duplicate occurrence")
            occurrences[k]=dict(sign=s,group=group,split=split,
                position="only" if len(signs)==1 else "initial" if i==0 else "final" if i==len(signs)-1 else "internal",
                relative_position=i/max(1,len(signs)-1),
                left=signs[i-1] if i else None,
                right=signs[i+1] if i+1<len(signs) else None,
                iconography=row.get("iconography"))
    families=defaultdict(dict)
    for r in runs:
        # Seeds are independent initializations, not resumed checkpoints.
        family=(r["reference"],r["model"],r["protocol"])
        seed=str(r["seed"])
        if seed in families[family]:
            raise ValueError("Duplicate run seed within model/reference/protocol")
        preds={}
        for x in r["occurrences"]:
            k=(x["id"],x["index"])
            if k in preds or k not in occurrences:
                raise ValueError("Unknown or duplicate predicted occurrence")
            reading=x.get("reading")
            if reading is not None and (not isinstance(reading,list) or not all(isinstance(v,str) and v for v in reading)):
                raise ValueError("Reading must be explicit phoneme tokens or null")
            consonants=checked_rate(x.get("consonant_fit"))
            vowels=checked_rate(x.get("vowel_fit"))
            heldout=checked_rate(x.get("heldout_score"))
            if heldout is not None and occurrences[k]["split"]=="train":
                raise ValueError("Held-out score assigned to training occurrence")
            preds[k]=dict(reading=tuple(reading) if reading else None,
                consonant_fit=consonants,vowel_fit=vowels,heldout_score=heldout)
        families[family][seed]=preds
    bysign=defaultdict(list)
    for k,occ in occurrences.items():
        bysign[occ["sign"]].append(k)
    report=[]
    tests=[]
    for family,seeds in sorted(families.items()):
        for sign,keys in sorted(bysign.items()):
            held=[k for k in keys if occurrences[k]["split"] in ("dev","test")]
            readings={s:Counter() for s in ("dev","test")}
            agreement=defaultdict(list)
            paired=defaultdict(list)
            scores=defaultdict(list)
            # Separate dev and test: no test used for exploratory alerts.
            for k in held:
                obs=[preds[k] for preds in seeds.values() if k in preds]
                usable=[x["reading"] for x in obs if x["reading"]]
                group=occurrences[k]["group"]
                split=occurrences[k]["split"]
                readings[split].update(usable)
                if len(usable)>=min_seeds:
                    agreement[split,group].append(Counter(usable).most_common(1)[0][1]/len(usable))
                fit=[x["consonant_fit"]-x["vowel_fit"] for x in obs
                     if x["consonant_fit"] is not None and x["vowel_fit"] is not None]
                if len(fit)>=min_seeds:
                    paired[split,group].append(statistics.mean(fit))
                v=[x["heldout_score"] for x in obs if x["heldout_score"] is not None]
                if len(v)>=min_seeds:
                    scores[split,group].append(statistics.mean(v))
            def group_values(source,split):
                return [statistics.mean(v) for (s,g),v in source.items() if s==split]
            dev=grouped_test(group_values(paired,"dev"))
            dev["eligible"]=dev["groups"]>=min_groups and len(seeds)>=min_seeds
            if dev["eligible"]:
                tests.append(dev)
            exploratory_keys=[k for k in keys if occurrences[k]["split"]!="test"]
            positions=Counter(occurrences[k]["position"] for k in exploratory_keys)
            contexts=Counter((occurrences[k]["left"],occurrences[k]["right"]) for k in exploratory_keys)
            images=Counter(occurrences[k]["iconography"] for k in exploratory_keys if occurrences[k]["iconography"] is not None)
            dev_agreement=group_values(agreement,"dev")
            test_agreement=group_values(agreement,"test")
            entry=dict(sign=sign,reference=family[0],model=family[1],protocol=family[2],
                seeds=len(seeds),occurrences=len(keys),artifact_groups=len({occurrences[k]["group"] for k in keys}),
                positions=dict(positions),position_entropy=entropy(positions),
                context_entropy=entropy(contexts),iconography_counts=dict(images),
                exploratory_artifact_groups=len({occurrences[k]["group"] for k in exploratory_keys}),
                mean_seed_agreement=statistics.mean(dev_agreement) if dev_agreement else None,
                mean_seed_agreement_test_descriptive=statistics.mean(test_agreement) if test_agreement else None,
                agreement_groups=len(dev_agreement),heldout_occurrences=len(held),
                reading_counts={s:[dict(phonemes=list(r),count=n) for r,n in counter.most_common()] for s,counter in readings.items()},
                consonant_minus_vowel_dev=dev,
                consonant_minus_vowel_test_descriptive=grouped_test(group_values(paired,"test")),
                heldout_score={s:(statistics.mean(v) if v else None) for s in ("dev","test")
                    for v in [group_values(scores,s)]})
            report.append(entry)
    holm(tests)
    for e in report:
        d=e["consonant_minus_vowel_dev"]
        flags=[]
        if d["eligible"] and d.get("holm_p",1.)<=.05 and d["median_delta"]>=.10:
            flags.append("inspect_consonantal_alternative")
        if e["agreement_groups"]>=min_groups and e["mean_seed_agreement"]<.5:
            flags.append("unstable_reading_inspect_model_or_reference")
        if e["exploratory_artifact_groups"]>=min_groups and e["position_entropy"] is not None and e["position_entropy"]<.5:
            flags.append("positionally_constrained_inspect_semantic_or_grammatical_role")
        e["exploratory_flags"]=flags
    return dict(schema_version=1,policy=dict(min_groups=min_groups,min_seeds=min_seeds,
        correction="Holm across eligible sign/reference/model/protocol dev tests",
        min_consonant_gap=.10,alpha=.05,thresholds="provisional; calibrate on known scripts"),
        warnings=["No flag establishes a phonetic or semantic reading.",
                  "Fit rates require comparable independently specified alignment evidence.",
                  "Iconography counts and position entropy are descriptive, not causal tests.",
                  "Test metrics are descriptive only; do not use for model selection."],
        signs=report)


def self_test():
    corpus=[]
    runs=[]
    for i in range(24):
        corpus.append(dict(id=str(i),group=str(i),split="dev" if i<12 else "test",
                           signs=["X","Y"],iconography="category-A"))
    for seed in range(3):
        preds=[]
        for row in corpus:
            for j in range(2):
                preds.append(dict(id=row["id"],index=j,reading=["k"] if j==0 else ["a"],
                    consonant_fit=1.,vowel_fit=0. if j==0 else 1.,heldout_score=.7))
        runs.append(dict(reference="synthetic",model="baseline",protocol="synthetic-v1",seed=seed,occurrences=preds))
    report=diagnose(corpus,runs)
    x,y=report["signs"]
    assert "inspect_consonantal_alternative" in x["exploratory_flags"]
    assert "inspect_consonantal_alternative" not in y["exploratory_flags"]
    assert x["mean_seed_agreement"]==1. and x["consonant_minus_vowel_dev"]["groups"]==12
    assert math.isclose(x["heldout_score"]["test"],.7)
    bad=[dict(corpus[0]),dict(corpus[-1],group=corpus[0]["group"])]
    try:
        diagnose(bad,[])
    except ValueError:
        pass
    else:
        raise AssertionError("Failed to detect split leakage")
    print("SYNTHETIC_DIAGNOSTIC_TEST_PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus",type=Path)
    ap.add_argument("--runs",type=Path,nargs="+")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test:
        self_test()
    else:
        if not all((a.corpus,a.runs,a.output)):
            ap.error("Provide --corpus --runs --output, or --self-test")
        corpus=json.loads(a.corpus.read_text(encoding="utf-8"))
        runs=[json.loads(p.read_text(encoding="utf-8")) for p in a.runs]
        report=diagnose(corpus,runs)
        a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
