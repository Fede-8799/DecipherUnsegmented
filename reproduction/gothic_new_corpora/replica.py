"""Historical sequence boundaries with explicit decisions on variant witnesses and missing data."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from urllib.parse import quote
import json
import runpy

from corpus_common import Block, basic_counts, chunks, input_files, ipa, norm, old, write_json, write_text, write_tsv

def make_reference(ed, root):
    stats=Counter()
    blocks=[]
    by_locus=defaultdict(dict)
    decisions=[]
    def invalid(t):
        if "numeral-mark" in t.flags: return "numeral"
        if "incomplete-form" in t.flags: return "incomplete"
        return "" if t.phon else "unreadable"
    for r in ed.bible:
        stats["source_readings"]+=1
        stats["source_word_occurrences"]+=len(r.tokens)
        for t in r.tokens:
            why=invalid(t)
            if why:
                stats["token_"+why]+=1
                decisions.append((r.sid,r.locus,r.wit,t.key,t.key,1,len(t.form),why,""))
        for run in chunks(r,invalid):
            b=Block(r.sid,run)
            size=len(b.text)
            key=b.text
            if size<4:
                why="shorter_than_4"
            elif size>100:
                why="longer_than_100"
            elif key in by_locus[r.locus]:
                why="same_locus_same_wr0"
            else:
                why="included"
            original=by_locus[r.locus].get(key,"")
            decisions.append((r.sid,r.locus,r.wit,run[0].key,run[-1].key,len(run),size,why,original))
            stats[why+"_tokens"]+=len(run)
            stats[why+"_blocks"]+=1
            if why=="included":
                by_locus[r.locus][key]=r.sid+"/"+run[0].key
                blocks.append(b)
    assert stats["source_word_occurrences"]==sum(row[5] for row in decisions)
    if root is not None:
        write_tsv(root/"audit/readings.tsv",("segment_id","locus","witness","first_token","last_token","tokens","characters","decision","earlier_occurrence"),decisions)
    return blocks,dict(stats)

def previous_counts(groups, manifest, tsv=None):
    stats=basic_counts(groups)
    if (stats["token_rows"],stats["sequences"])!=(manifest["counts"]["token_rows"],manifest["counts"]["segments"]):
        raise ValueError("Previous reference membership mismatch.")
    if tsv:
        import csv
        import hashlib
        if hashlib.sha256(tsv.read_bytes()).hexdigest()!=manifest["outputs"]["gothic-pgm.tsv"]:
            raise ValueError("Incorrect previous TSV")
        with tsv.open(encoding="utf8") as f:
            it=csv.DictReader(f,delimiter="\t")
            positives=0
            for i,b in enumerate(groups):
                for j,t in enumerate(b.tokens):
                    row=next(it)
                    assert (int(row["sentence_idx"]),int(row["word_idx"]),row["lost_token"])==(i,j,old.word("got",t.form,t.phon))
                    positives+=bool(row["lost_stems"] and row["known_stems"])
            assert next(it,None) is None and positives==manifest["counts"]["matched_token_rows"]
    return stats

def lexical_layer(ed, blocks, snap, gomorph, xib, root):
    classes=dict(runpy.run_path(str(gomorph))["MorphClassRegistry"]().items())
    pgstem=runpy.run_path(str(xib/"scripts/stemmer_FH.py"))["get_germ_stem"]
    stats=Counter()
    @lru_cache(maxsize=None)
    def lemma_data(ref):
        e=ed.lemmas.get(ref)
        if e is None: return "",()
        raw=e.findtext("form") or ""
        lemma=norm(raw)
        infl=e.find("inflection")
        cls=classes.get(int(infl.get("class"))) if infl is not None else None
        if cls is None: return lemma,()
        try:
            result=cls(raw.lower()).Root
            values=[result.value] if result.is_simple else [v for _,v in result.items()]
        except (ValueError,AssertionError,KeyError,TypeError,RuntimeError,AttributeError,IndexError):
            stats["unusable_morphology_classes_or_lemma_instances"]+=1
            return lemma,()
        return lemma,tuple(sorted({norm(v) for v in values if isinstance(v,str) and v}))
    edges=defaultdict(lambda:defaultdict(list))
    terms={}
    qualified={"inherited","m","n","f","pl","n or m"}
    with ZipFile(snap/"kaikki-relations.zip") as z:
        entries=[json.loads(line) for line in z.read("relations.jsonl").splitlines()]
    for e in entries:
        head=e["head"].lower().lstrip("*")
        if not old.PG_CHARS.fullmatch(old.strip_diacritics(head)):continue
        stem=pgstem(head).split("@",1)[1].split(":",1)[0]
        def pgipa(s):
            return old.check_ipa("pgm",old.strip_diacritics(s).translate(old.PG_IPA))
        ripa,seglen=pgipa(stem)
        headipa,_=pgipa(head)
        if not headipa or not 4<=len(stem)<=10 or not 4<=seglen<=10:continue
        for d in e["descendants"]:
            stats["source_descendants_of_eligible_heads"]+=1
            if set(d.get("raw_tags",[])+d.get("tags",[]))-qualified or d.get("sense"):
                stats["qualified_or_sense_specific_descendants_excluded"]+=1
                continue
            got=norm(d.get("word") or d.get("roman") or "")
            roman=norm(d.get("roman") or "")
            if not old.GOTHIC_CHARS.fullmatch(got) or (roman and old.strip_diacritics(roman)!=got):
                stats["unusable_or_disagreeing_spellings"]+=1
                continue
            term=old.stem("pgm",head,stem,0,ripa)
            terms[term]=(head,stem,ripa,old.word("pgm",head,headipa))
            edges[got][term].append((e["line"],d["descendant_index"],e["raw_line_sha256"],
                                     d.get("word",""),d.get("roman",""),"|".join(d.get("raw_tags",[]))))
    used=set()
    used_pairs=set()
    got_table=[]
    pairs=[]
    for i,b in enumerate(blocks):
        for j,t in enumerate(b.tokens):
            ref=t.refs[0] if len(t.refs)==1 else ""
            lemma,roots=lemma_data(ref) if ref else ("",())
            lemma_serial=old.word("got",lemma,ipa(lemma)) if lemma and ipa(lemma) else ""
            possible=edges.get(lemma,{})
            local=[root for root in roots if 4<=len(root)<=10 and t.form.startswith(root) and ipa(root)] if possible else []
            stems="|".join(old.stem("got",t.form,root,0,ipa(root)) for root in local)
            if not ref: status="ambiguous_or_missing_gothic_lemma"
            elif not possible: status="no_eligible_lexical_edge"
            elif not local: status="no_verified_surface_prefix"
            else: status="attested_descendant_link_and_derived_prefix"
            if stems:
                for term in sorted(possible):
                    used.add(term)
                    used_pairs.add((lemma,term))
                    pairs.append((i,j,term))
            got_table.append((i,j,t.wid,ref,lemma,lemma_serial,stems,status))
            stats[status]+=1
    terms_sorted=sorted(used)
    ids={k:"PG%04d"%(i+1) for i,k in enumerate(terms_sorted)}
    rows=[]
    for lemma,term in sorted(used_pairs):
        head=terms[term][0]
        url="https://en.wiktionary.org/wiki/Reconstruction:Proto-Germanic/"+quote(head,safe="")
        for evidence in sorted(edges[lemma][term]):
            rows.append((lemma,ids[term],*evidence,url))
    if root is not None:
        write_tsv(root/"gold/gothic.tsv",("sentence_idx","word_idx","wulfila_token","wulfila_lemma","lemma_form","lost_lemma","lost_stems","status"),got_table)
        write_tsv(root/"gold/links.tsv",("sentence_idx","word_idx","pg_id"),((i,j,ids[term]) for i,j,term in pairs))
        write_tsv(root/"lexicon/terms.tsv",("pg_id","head","stem","ipa","known_word","known_stem"),
                  ((ids[k],*terms[k],k) for k in terms_sorted))
        write_tsv(root/"lexicon/evidence.tsv",("gothic_lemma","pg_id","jsonl_line","descendant_index","sha256_raw_line","source_gothic","source_roman","source_tags","entry_url"),rows)
        write_text(root/"input/pgm.stems","".join(x+"\n" for x in terms_sorted))
    stats.update({"positive_rows":sum(row[-1]=="attested_descendant_link_and_derived_prefix" for row in got_table),
                  "occurrence_target_edges":len(pairs),"gothic_lemma_pg_edges":len(used_pairs),
                  "distinct_known_heads":len({terms[k][0] for k in used}),
                  "distinct_written_stems":len({terms[k][1] for k in used}),
                  "serialized_lexicon_entries":len(used),"unique_stem_ipa":len({terms[k][2] for k in used}),
                  "source_evidence_rows":len(rows)})
    return terms_sorted,dict(stats)

