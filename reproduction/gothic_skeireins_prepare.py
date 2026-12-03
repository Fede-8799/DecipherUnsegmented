"""Freeze source-only Skeireins chunks; never read <analysis> or lemmas.xml."""
import argparse,collections,csv,hashlib,io,json,unicodedata,zipfile,xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from rebuild_gothic_independent import GOTHIC_CHARS,normalize_gothic,check_ipa,RuleBasedTranscriber
PIN="1f6498c8f4e31d984543d4e48e9a448f77f531c823cf98aa6618708428074f73"
CROSS="30f2cbbc203a54c30ec638372abf62121fe824b442351532ebcadde0ec4d501d"
CORPUS="8d24bc4e1c94eef2d94f49fa1b75937ca65477a4ac13b33edbfbc198cea45298"
VOCAB="cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d"
XMLID="{http://www.w3.org/XML/1998/namespace}id"
FIELDS=("sentence_idx","word_idx","lost_token","lost_lemma","known_tokens","known_lemmas","lost_stems","known_stems")
def sha(x): return hashlib.sha256(x).hexdigest()
def tag(x):return x.tag.rsplit("}",1)[-1]
def base(s):
    trans=str.maketrans({"σ":"ƕ","ϲ":"ƕ","б":"ƕ","ï":"i","ʍ":"ƕ","Ᵹ":"g"})
    return "".join(c for c in unicodedata.normalize("NFD",s.casefold().replace("(·)","ƕ").translate(trans)) if c.isalpha())
def forms(seg):
    return [z for t in seg.findall("token") if (z:=base(t.findtext("form","")))]
def windows(seq,n):return (tuple(seq[i:i+n]) for i in range(len(seq)-n+1))
def join_ipa(parts):return "".join(parts)

def prepare(args):
    source=args.archive.read_bytes()
    assert sha(source)==PIN
    cross=json.loads(args.crosswalk.read_text())
    canon=json.dumps(cross,sort_keys=True,separators=(",",":")).encode()
    assert sha(canon)==CROSS and cross["archive_sha256"]==PIN and len(cross["matches"])==37
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        tokens=ET.fromstring(z.read("tokens.xml"))
        ed=ET.fromstring(z.read("edition.xml"))
    book=next(x for x in ed.iter() if x.get(XMLID)=="B19")
    qmask={(l.get("n"),a.get("n")) for l in book.findall("{*}div") for a in l.findall("{*}ab")
           if any(tag(x) in ("quote","q","cit") for x in a.iter())}
    primary=[s for s in tokens.iter("segment") if s.get("type")=="biblical" and s.get("var") is None]
    assert len(primary)==3050
    grams={g for s in primary for g in windows(forms(s),5)}
    allsk={s.get("id"):s for s in tokens.iter("segment") if s.get("type")=="skeireins" and s.get("var") is None}
    masked={k for x in cross["matches"] for k in x["segments"]}
    assert len(allsk)==71 and len(masked)==49 and masked<=set(allsk)
    allowed=[k for k,s in allsk.items() if k not in masked and (s.get("unit"),s.get("n")) not in qmask
             and not any(g in grams for g in windows(forms(s),5))]
    assert allowed==cross["remaining"] and len(allowed)==22 and sum(len(forms(allsk[k])) for k in allowed)==499
    assert sha(args.corpus.read_bytes())==CORPUS and sha(args.vocab.read_bytes())==VOCAB
    # Read only the frozen canonical Biblical input columns. Never inspect annotations.
    with args.corpus.open(encoding="utf-8",newline="") as f:
        grouped=collections.defaultdict(list)
        for row in csv.DictReader(f,delimiter="\t"):
            lg,x,y=row["lost_token"].split(";")
            assert lg=="got" and y.startswith("{") and y.endswith("}")
            grouped[row["sentence_idx"]].append((x,y[1:-1]))
    assert len(grouped)==3879
    ortho={"".join(x for x,y in part) for part in grouped.values()}
    ipa={join_ipa(y for x,y in part) for part in grouped.values()}
    ipag={g for part in grouped.values() for g in windows([y for x,y in part],5)}
    char_set={c for x in ortho for c in x}
    tr=RuleBasedTranscriber("got")
    @lru_cache(None)
    def transcribe(x):
        raw,=tr._transcribe(x)
        return check_ipa("got",raw.replace("q","kʷ"))[0]
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    rejection=collections.Counter()
    items=[]
    def chunk(seg):
        cur=[]; nch=0
        for token in seg.findall("token"):
            x=normalize_gothic(token.findtext("form"))
            y=transcribe(x) if GOTHIC_CHARS.fullmatch(x) else ""
            if not y or nch+len(x)>100:
                if cur: yield cur
                cur=[];nch=0
            if y:
                cur.append((x,y));nch+=len(x)
            else:
                rejection["untranscribable_tokens"]+=1
        if cur: yield cur
    for k in allowed:
        s=allsk[k]
        for ix,part in enumerate(chunk(s)):
            surf="".join(x for x,y in part); ph=join_ipa(y for x,y in part)
            bad=[]
            if len(surf)<4: bad.append("too_short")
            if surf in ortho: bad.append("exact_model_text")
            if ph in ipa: bad.append("exact_training_IPA")
            if any(g in ipag for g in windows([y for x,y in part],5)): bad.append("training_IPA_5token")
            if set(surf)-char_set: bad.append("unsupported_model_text")
            if bad:
                rejection.update(bad); continue
            items.append((k,ix,s.get("unit"),surf,ph))
    assert len({(k,ix) for k,ix,u,x,y in items})==len(items)
    assert len(items)>=12 and len({u for k,ix,u,x,y in items})>=5, "Insufficient independent chunks after blind exclusions"
    # Exactly one pseudo-token per chunk; no source word boundaries, stem, tokenizes, or labels are given to the model.
    def write(path,entries):
        with path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,FIELDS,delimiter="\t",lineterminator="\n")
            w.writeheader()
            for i,(x,y) in enumerate(entries):
                w.writerow({**{k:"" for k in FIELDS},"sentence_idx":i,"word_idx":0,"lost_token":f"got;{x};{{{y}}}"})
    write(out/"biblical_blind.tsv",[("".join(x for x,y in part),join_ipa(y for x,y in part)) for part in grouped.values()])
    write(out/"skeireins_blind.tsv",[(x,y) for _,_,_,x,y in items])
    meta=[{"sentence_idx":i,"segment_id":k,"chunk_within_segment":ix,"leaf":u,
           "chars":len(x),"text_sha256":sha(x.encode()),"IPA_sha256":sha(y.encode())}
          for i,(k,ix,u,x,y) in enumerate(items)]
    info={"corpus_scope":"Skeireins, prospective closed-set transfer; not scored",
          "archive_sha256":PIN,"crosswalk_sha256":CROSS,"training_corpus_sha256":CORPUS,
          "development_vocabulary_sha256":VOCAB,"eligible_source_ids":allowed,"blind_chunks":meta,
          "rejections":dict(rejection),"orthographic_and_IPA_overlap_checked":True,
          "blank_labels_and_one_pseudotoken_per_chunk":True,
          "min_gate_chunks":12,"min_gate_leaves":5,
          "model_input_format":"text (IPA also checked for overlap)"}
    (out/"manifest.json").write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")
    print("SKEIREINS_BLIND_MANIFEST",json.dumps(info,sort_keys=True))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("archive","crosswalk","corpus","vocab","out"):
        ap.add_argument(key,type=Path)
    prepare(ap.parse_args())
