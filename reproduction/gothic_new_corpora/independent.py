"""Split by work/witness; use edition evidence and verbatim overlap only."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import groupby
from zipfile import ZipFile
import json
import re
from lxml import etree as ET
from corpus_common import (Block, Reading, Token, TEI, XMLID, basic_counts, canon_locus,
                           chunks, input_files, ipa, norm, sha, write_json, write_text, write_tsv)

TARGET=40518
SEED="federico-gothic-proiel-loci-v1"

def bible_index(edition):
    ngrams=defaultdict(set)
    unsegmented=[]
    def index(seq):
        for i in range(len(seq)-2):
            triple=seq[i:i+3]
            if all(t.phon and "incomplete-form" not in t.flags for t in triple):
                ngrams[tuple(t.form for t in triple)].add("/".join(dict.fromkeys(t.locus for t in triple)))
    by_witness=defaultdict(list)
    for r in edition.bible:
        for run in chunks(r,lambda t:not t.phon or "incomplete-form" in t.flags):
            index(run)
            unsegmented.append(("".join(t.form for t in run),r.locus))
        by_witness[(r.book,r.wit)].append(r)
    # Also index trigrams crossing consecutive numbered verses in the same chapter.
    for group in by_witness.values():
        prev=None
        for r in group:
            if prev and prev.unit==r.unit and prev.num.isdigit() and r.num.isdigit() and int(r.num)==int(prev.num)+1:
                index(prev.tokens[-2:]+r.tokens[:2])
            prev=r
    return ngrams,unsegmented

def split_long(tokens,strong_after):
    start=0
    while start<len(tokens):
        end=start
        length=0
        punctuation=None
        while end<len(tokens) and length+len(tokens[end].form)<=100:
            length+=len(tokens[end].form)
            if tokens[end].key in strong_after:
                punctuation=end+1
            end+=1
        if end==start:end=start+1
        elif end<len(tokens) and punctuation is not None:end=punctuation
        yield tokens[start:end]
        start=end

def core(ed,root):
    ngrams,unseg=bible_index(ed)
    reasons=defaultdict(set)
    parallels=defaultdict(set)
    ledger=[]
    selected=[]
    seen=set()
    comparable=[]
    long_run_tokens=0
    reading_by_token={t.key:r for r in ed.minor for t in r.tokens}
    # Scan before removing editorial words so exclusions never manufacture a quotation.
    for r in ed.minor:
        for t in r.tokens:
            for label in t.flags:
                if label in {"quote","q","add","del","unclear","gap","lacunaStart","lacunaEnd","incomplete-form","numeral-mark"}:
                    reasons[t.key].add(label)
            if not t.phon:reasons[t.key].add("unreadable")
        for run in chunks(r,lambda t:not t.phon or "incomplete-form" in t.flags):
            for i in range(len(run)-2):
                tri=run[i:i+3]
                loci=ngrams.get(tuple(t.form for t in tri))
                if loci:
                    for t in tri:
                        reasons[t.key].add("biblical_trigram")
                        parallels[t.key].update(loci)
        for original in chunks(r,lambda t:reasons.get(t.key)):
            original_size=sum(len(t.form) for t in original)
            if original_size>100:
                long_run_tokens+=len(original)
            for run in split_long(original,ed.strong_after):
                b=Block(r.sid,run)
                if not 4<=len(b.text)<=100: reason="outside_engine_length"
                elif b.text in seen: reason="duplicate_wr0"
                else:
                    hits={loc for text,loc in unseg if b.text in text}
                    reason="whole_wr0_in_bible" if hits else ""
                    if hits:
                        for t in run:parallels[t.key].update(hits)
                if reason:
                    for t in run:reasons[t.key].add(reason)
                else:
                    if original_size<=100:comparable.append((len(selected),b.locus,b.wit,len(run)))
                    selected.append(b)
                    seen.add(b.text)
    selected_ids={t.key for b in selected for t in b.tokens}
    assert selected_ids.isdisjoint(reasons)
    for r in ed.minor:
        for t in r.tokens:
            why="|".join(sorted(reasons.get(t.key,()))) or "retained"
            ledger.append((r.locus,r.sid,r.wit,t.key,t.pos,t.raw,t.form,why,"|".join(sorted(parallels.get(t.key,())))))
    write_tsv(root/"audit/token_decisions.tsv",("locus","reading","witness","source_token","pos","source_form","form","decision_flags","biblical_parallel_loci"),ledger)
    write_tsv(root/"audit/lacunae.tsv",("reading","marker","preceding_word_in_reading"),
              (m for m in ed.markers if m[0] in {r.sid for r in ed.minor}))
    write_tsv(root/"reference/work_witness.tsv",("book","work","witness","raw_tokens","retained_tokens","retained_sequences","stratum"),
              ((book,ed.booknames[book][0],wit,sum(len(r.tokens) for r in ed.minor if r.wit==wit and r.book==book),
                sum(len(b.tokens) for b in selected if ed.by_id[b.source].book==book and b.wit==wit),
                sum(ed.by_id[b.source].book==book and b.wit==wit for b in selected),
                "commentary" if book=="19" else "documentary")
               for book,wit in sorted({(r.book,r.wit) for r in ed.minor})))
    write_tsv(root/"reference/documentary_sequence_ids.tsv",("sentence_idx","locus","witness"),
              ((i,b.locus,b.wit) for i,b in enumerate(selected) if ed.by_id[b.source].book in ("20","21")))
    # Copy the three identified divs verbatim as XML nodes, including apparatus and explicit gaps.
    extract=ET.Element("extract",source="Project Wulfila, edition.xml (2026-06-11); Streitberg 1919")
    for b in ed.tei.iter(TEI+"div"):
        if b.get("type")=="book" and b.get("n") in ("19","20","21"):
            extract.append(deepcopy(b))
    target=root/"reference/wulfila-minor.xml"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(ET.tostring(extract,encoding="UTF-8",xml_declaration=True))
    assert len(reading_by_token)==len(ledger)==len(reasons)+len(selected_ids)
    write_tsv(root/"reference/unsplit_comparable_sequence_ids.tsv",("sentence_idx","locus","witness","tokens"),comparable)
    counts=basic_counts(selected)
    counts["tokens_in_raw_runs_over_100_before_subdivision"]=long_run_tokens
    counts["retained_tokens_without_subdivision"]=sum(x[3] for x in comparable)
    counts.update({"source_tokens":len(ledger),"excluded_distinct_tokens":len(reasons),
                   "excluded_flags_nonexclusive":dict(Counter(k for v in reasons.values() for k in v)),
                   "tei_quote_elements":len(extract.findall(".//"+TEI+"quote")),
                   "tei_q_elements":len(extract.findall(".//"+TEI+"q")),
                   "source_readings":len(ed.minor),
                   "documentary_tokens":sum(len(b.tokens) for b in selected if ed.by_id[b.source].book!="19")})
    return selected,counts

def matched(ed,snap,root):
    with ZipFile(snap/"proiel-20180408.zip") as z:
        doc=ET.fromstring(z.read("gothic-nt.xml")).find("source")
    stats=Counter()
    refs=defaultdict(list)
    source_order=[]
    all_rows=[]
    token_by_key={}
    wit_per_locus=defaultdict(set)
    for sentence in doc.iter("sentence"):
        run=[]
        prev=""
        sid=sentence.get("id")
        def finish():
            if not run:return
            b=Block("P"+sid,run.copy())
            reason="eligible" if 4<=len(b.text)<=100 else "outside_engine_length"
            if reason=="eligible":
                refs[b.locus].append(b)
                source_order.append(b)
            else:
                stats[reason+"_tokens"]+=len(run)
            for t in run:
                all_rows.append((t.key,t.locus,t.wid,reason))
            run.clear()
        for pos,x in enumerate(sentence.findall("token"),1):
            key="P"+x.get("id")
            raw=x.get("form")
            stats["all_xml_token_nodes"]+=1
            if not raw:
                stats["empty_syntactic_nodes"]+=1
                continue  # a null syntax node is not an orthographic gap
            stats["source_surface_token_occurrences"]+=1
            locus=canon_locus(x,ed)
            fid=dict(v.split("=",1) for v in (x.get("foreign-ids") or "").split(",") if "=" in v)
            wid="T"+fid["token_id"] if fid.get("token_id") else ""
            wit=fid.get("witness") or ""
            form=norm(raw)
            exclusion=""
            # Inkless syntax nodes and paratext never enter the sampling frame.
            if not locus:exclusion="noncanonical_locus"
            elif not wid:exclusion="no_wulfila_token_id"
            elif wid not in ed.by_token:exclusion="unresolved_source_id"
            elif ed.by_token[wid].locus!=locus or ed.by_token[wid].wit!=wit:exclusion="locus_or_witness_disagreement"
            elif norm(ed.by_token[wid].raw)!=form:exclusion="conflicting_source_spelling"
            elif "·" in raw:exclusion="numeral"
            elif not ipa(form) or "_" in raw:exclusion="incomplete_or_unreadable"
            if locus!=prev or exclusion or (wid and wid in ed.by_token and ed.by_token[wid].boundary):
                finish()
            prev=locus
            if exclusion:
                stats[exclusion+"_tokens"]+=1
                all_rows.append((key,locus,wid,exclusion))
                continue
            assert key not in token_by_key
            token=Token(key,wid,"P"+sid,locus,wit,raw,form,ipa(form),work=locus.split(".")[0],pos=pos)
            token_by_key[key]=token
            wit_per_locus[locus].add(wit)
            run.append(token)
        finish()
    assert all(len(s)==1 for s in wit_per_locus.values())
    accepted=set()
    already_text={}
    already_ids=set()
    samplelog=[]
    total=0
    stopped=False
    for locus in sorted(refs,key=lambda l:(sha(SEED+"|"+l),l)):
        group=[]
        local=set()
        skips=[]
        for b in refs[locus]:
            if b.text in already_text or b.text in local:
                skips.append(b)
            else:
                local.add(b.text)
                group.append(b)
        count=sum(len(b.tokens) for b in group)
        if stopped:
            state="after_cutoff"
        elif total+count>TARGET and abs(total-TARGET)<=abs(total+count-TARGET):
            state="nearest_prefix_stops_before_locus"
            stopped=True
        else:
            state="selected"
            for b in group:
                for t in b.tokens:
                    assert t.wid not in already_ids
                    already_ids.add(t.wid)
                accepted.add(id(b))
                already_text[b.text]=b.source
            total+=count
            if total>=TARGET:stopped=True
        samplelog.append((locus,sha(SEED+"|"+locus),sum(len(b.tokens) for b in refs[locus]),count,
                          sum(len(b.tokens) for b in skips),state,total))
    selected=[b for b in source_order if id(b) in accepted]
    assert len(already_ids)==total
    write_tsv(root/"audit/locus_sampling.tsv",("locus","selection_sha256","eligible_tokens","tokens_after_duplicate_check","duplicate_tokens_at_decision","decision","cumulative_selected"),samplelog)
    selected_ids={t.key for b in selected for t in b.tokens}
    write_tsv(root/"audit/source_tokens.tsv",("proiel_id","locus","wulfila_id","eligibility","selected"),
              ((key,loc,wid,rule,int(key in selected_ids)) for key,loc,wid,rule in all_rows))
    stats.update(basic_counts(selected))
    stats.update({"eligible_before_dedup":sum(len(b.tokens) for b in source_order),"frame_loci":len(refs),
                  "target":TARGET,"deviation_from_target":total-TARGET})
    assert stats["source_surface_token_occurrences"]==len(all_rows)
    return selected,dict(stats)

def overlap(root, blocks, replica, previous, ed):
    indices=[]
    for reference in (replica,previous):
        ids={t.wid:t for b in reference for t in b.tokens}
        loci={b.locus for b in reference}
        exact=defaultdict(set)
        for b in reference:
            exact[b.text].add(b.locus)
        indices.append((ids,loci,exact))
    biblical_loci={r.locus for r in ed.bible}
    counts=Counter()
    per=defaultdict(Counter)
    rows=[]
    for i,b in enumerate(blocks):
        record=per[b.locus]
        record["tokens"]+=len(b.tokens)
        record["sequences"]+=1
        record["in_bible"]=int(b.locus in biblical_loci)
        vals=[]
        for label,(ids,loci,exact) in zip(("replica","previous"),indices):
            hits=exact.get(b.text,set())
            shared=sum(t.wid in ids for t in b.tokens)
            same=sum(t.wid in ids and t.form==ids[t.wid].form for t in b.tokens)
            vals.extend((int(b.locus in loci),shared,same,"|".join(sorted(hits))))
            record[label+"_locus"]=int(b.locus in loci)
            record[label+"_ids"]+=shared
            record[label+"_identical_forms_at_id"]+=same
            record[label+"_exact_sequences"]+=int(bool(hits))
            counts[label+"_shared_source_token_ids"]+=shared
            counts[label+"_same_form_at_shared_id"]+=same
            counts[label+"_exact_sequences"]+=int(bool(hits))
            counts[label+"_tokens_in_exact_sequences"]+=len(b.tokens)*bool(hits)
        rows.append((i,b.locus,b.source,len(b.tokens),*vals))
    cols=("sentence_idx","locus","source_segment","tokens","replica_locus","replica_token_ids","replica_same_form_at_id","replica_identical_wr0_loci","previous_locus","previous_token_ids","previous_same_form_at_id","previous_identical_wr0_loci")
    write_tsv(root/"audit/overlap_sequences.tsv",cols,rows)
    cols=("tokens","sequences","in_bible","replica_locus","replica_ids","replica_identical_forms_at_id","replica_exact_sequences",
          "previous_locus","previous_ids","previous_identical_forms_at_id","previous_exact_sequences")
    write_tsv(root/"audit/overlap_loci.tsv",("locus",*cols),((k,*(v[c] for c in cols)) for k,v in sorted(per.items())))
    for label in ("replica","previous"):
        counts[label+"_shared_loci"]=sum(v[label+"_locus"] for v in per.values())
        counts[label+"_tokens_at_shared_loci"]=sum(v["tokens"] for v in per.values() if v[label+"_locus"])
    counts["total_loci"]=len(per)
    counts["raw_biblical_loci_in_common"]=sum(v["in_bible"] for v in per.values())
    return dict(counts)

