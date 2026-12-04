"""Gothic corpus conversion. All offsets and lengths in the text input are Unicode code points."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from lxml import etree as ET
import rebuild_gothic_independent as old
from xib.aligned_corpus.transcriber import RuleBasedTranscriber

XMLID = "{http://www.w3.org/XML/1998/namespace}id"
TEI = "{http://www.tei-c.org/ns/1.0}"
COLS = old.COLUMNS
TR = RuleBasedTranscriber("got")
PROIEL = {"MATT":"Mt","JOHN":"Jn","LUKE":"Lk","MARK":"Mk","ROM":"Rom",
          "1COR":"1Cor","2COR":"2Cor","EPH":"Eph","GAL":"Gal","PHIL":"Php",
          "COL":"Col","1THESS":"1Thess","2THESS":"2Thess","1TIM":"1Tim",
          "2TIM":"2Tim","TIT":"Tit","PHILEM":"Phm"}

def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")

def write_json(path, value):
    write_text(path,json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)+"\n")

def write_tsv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as out:
        writer=csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)

def source_check(path, expected):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:
        raise ValueError("Wrong snapshot "+str(path))

def norm(raw):
    # Historical gen_corpus_tsv clean_special_chars plus the fork's Gothic normalization.
    return old.normalize_gothic(raw).replace("û","u").replace("~","").translate(str.maketrans("","","[]()"))

@lru_cache(maxsize=None)
def ipa(form):
    if not old.GOTHIC_CHARS.fullmatch(form or ""):
        return ""
    raw, = TR._transcribe(form)
    return old.check_ipa("got", raw.replace("q", "kʷ"))[0]

@dataclass
class Token:
    key: str
    wid: str
    sid: str
    locus: str
    wit: str
    raw: str
    form: str
    phon: str
    refs: tuple = ()
    flags: tuple = ()
    boundary: bool = False
    work: str = ""
    pos: int = 0

@dataclass
class Reading:
    sid: str
    locus: str
    wit: str
    kind: str
    var: str
    book: str
    unit: str
    num: str
    tokens: list = field(default_factory=list)

@dataclass
class Block:
    source: str
    tokens: list
    @property
    def text(self):
        return "".join(t.form for t in self.tokens)
    @property
    def locus(self):
        return self.tokens[0].locus
    @property
    def wit(self):
        return self.tokens[0].wit

class Edition:
    def __init__(self, snap):
        with ZipFile(snap/"wulfila-xml.zip") as z:
            self.tei=ET.fromstring(z.read("edition.xml"))
            xml=ET.fromstring(z.read("tokens.xml"))
            self.lemmas={e.get("id"):e for e in ET.fromstring(z.read("lemmas.xml"))}
        labels={}
        self.markers=[]
        self.strong_after=set()
        for rdg in self.tei.iter(TEI+"rdg"):
            sid=rdg.get(XMLID)
            boundary=False
            previous=""
            for el in rdg.iter():
                if el.tag==TEI+"pc" and previous and (el.text or "").strip() in (".","!","?",":",";"):
                    self.strong_after.add(previous)
                if el.tag in (TEI+"lacunaStart",TEI+"lacunaEnd",TEI+"gap"):
                    self.markers.append((sid,ET.QName(el).localname,previous))
                    boundary=True
                if el.tag != TEI+"w":
                    continue
                key=el.get(XMLID)
                flags={ET.QName(a).localname for a in el.iterancestors() if a.tag in (TEI+"quote",TEI+"q")}
                flags.update(ET.QName(a).localname for a in el.iterdescendants()
                             if a.tag in (TEI+"add",TEI+"del",TEI+"unclear",TEI+"gap",TEI+"lacunaStart",TEI+"lacunaEnd"))
                labels[key]=(tuple(sorted(flags)), boundary)
                boundary=False
                previous=key
        self.readings=[]
        self.by_id={}
        self.by_token={}
        self.booknames={}
        for b in xml:
            num,abbr=b.get("id"),b.get("abbreviation")
            self.booknames[num]=(b.get("name"),abbr)
            for s in b.findall("segment"):
                locus=".".join((abbr,s.get("unit") or "",s.get("n") or ""))
                r=Reading(s.get("id"),locus,s.get("wit") or "",s.get("type"),s.get("var") or "",
                          num,s.get("unit") or "",s.get("n") or "")
                for pos,t in enumerate(s.findall("token"),1):
                    key=t.get("id")
                    flags,barrier=labels.get(key,((),False))
                    raw=t.findtext("form") or ""
                    if "·" in raw:
                        flags=flags+("numeral-mark",)
                    if "_" in raw or "…" in raw or "..." in raw:
                        flags=flags+("incomplete-form",)
                    surface=norm(raw)
                    refs=tuple(sorted({x.get("ref") for x in t.findall("analysis/lemma") if x.get("ref")}))
                    tok=Token(key,key,r.sid,locus,r.wit,raw,surface,ipa(surface),refs,
                              flags,barrier,abbr,pos)
                    if key in self.by_token:
                        raise ValueError("Duplicate Wulfila token "+key)
                    self.by_token[key]=tok
                    r.tokens.append(tok)
                self.readings.append(r)
                self.by_id[r.sid]=r
        self.bible=[r for r in self.readings if r.kind=="biblical" and int(r.book)<=18]
        self.minor=[r for r in self.readings if r.book in ("19","20","21")]

def chunks(reading, reason, honor_markers=True):
    """No join across an excluded token or explicit source lacuna."""
    current=[]
    for t in reading.tokens:
        if (t.boundary and honor_markers) or reason(t):
            if current:
                yield current
            current=[]
        if not reason(t):
            current.append(t)
    if current:
        yield current

def prior_groups(ed):
    """Replay the pinned fork's text selection without reading its etymological columns."""
    blocks=[]
    for r in ed.bible:
        if r.var:
            continue
        run=[]
        size=0
        for t in r.tokens:
            f=old.normalize_gothic(t.raw)
            can=bool(ipa(f))
            if not can or size+len(f)>100:
                if 4<=size<=100:
                    blocks.append(Block(r.sid,run))
                run=[]
                size=0
            if can:
                # The old spelling and IPA can differ from the new edition.
                run.append(Token(t.key,t.wid,t.sid,t.locus,t.wit,t.raw,f,ipa(f),pos=t.pos))
                size+=len(f)
        if 4<=size<=100:
            blocks.append(Block(r.sid,run))
    return blocks

def canon_locus(t, edition):
    if t.get("citation-part"):
        try:
            book,cv=t.get("citation-part").split()
            chapter,verse=cv.split(".")
            if chapter.isdigit() and verse.isdigit():
                canonical=".".join((PROIEL[book],str(int(chapter)),str(int(verse))))
                return canonical
        except (ValueError,KeyError):
            pass
    return ""

def input_files(root,blocks):
    write_text(root/"input/wr0.txt","".join(b.text+"\n" for b in blocks))
    write_tsv(root/"input/engine.tsv",COLS,
              ((i,j,old.word("got",t.form,t.phon),"","","","","")
               for i,b in enumerate(blocks) for j,t in enumerate(b.tokens)))
    write_tsv(root/"reference/tokens.tsv",
              ("sentence_idx","word_idx","source_token","wulfila_token","source_segment","locus","witness",
               "position","source_form","form","ipa","editorial_flags","start","end_exclusive"),
              token_reference(blocks))
    write_tsv(root/"reference/sequences.tsv",
              ("sentence_idx","source_segment","locus","witness","tokens","characters","sha256_wr0"),
              ((i,b.source,b.locus,b.wit,len(b.tokens),len(b.text),sha(b.text)) for i,b in enumerate(blocks)))

def token_reference(blocks):
    for i,b in enumerate(blocks):
        offset=0
        for j,t in enumerate(b.tokens):
            end=offset+len(t.form)
            yield (i,j,t.key,t.wid,t.sid,t.locus,t.wit,t.pos,t.raw,t.form,t.phon,
                   "|".join(t.flags),offset,end)
            offset=end

def basic_counts(blocks):
    forms=[t.form for b in blocks for t in b.tokens]
    by=Counter(b.text for b in blocks)
    return dict(token_rows=len(forms),sequences=len(blocks),characters=sum(map(len,forms)),
                surface_types=len(set(forms)),unique_loci=len({b.locus for b in blocks}),
                exact_duplicate_sequences_beyond_first=sum(n-1 for n in by.values()),
                source_ids_repeated=len(forms)-len({t.key for b in blocks for t in b.tokens}))

