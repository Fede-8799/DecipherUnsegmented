"""One predeclared cross-book skip-prior ablation on frozen Gothic scores."""
import collections
import csv
import functools
import itertools
import math
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ALPHA = 0.5


def recover_book_chunks(wulfila, corpus):
    """Rebuild chunk attribution from public surface forms alone; exact TSV surface gate."""
    from rebuild_gothic_independent import (checked, WULFILA_SHA, normalize_gothic,
        GOTHIC_CHARS, RuleBasedTranscriber, check_ipa)
    checked(wulfila,WULFILA_SHA)
    with ZipFile(wulfila) as archive:
        xml=ET.fromstring(archive.read("tokens.xml"))
    transcriber=RuleBasedTranscriber("got")
    @functools.lru_cache(maxsize=None)
    def valid(form):
        if not GOTHIC_CHARS.fullmatch(form):
            return False
        raw,=transcriber._transcribe(form)
        return bool(check_ipa("got",raw.replace("q","kʷ"))[0])
    chunks=[]
    forms, books, chars=[],set(),0
    def flush():
        nonlocal forms,books,chars
        if 4<=chars<=100:
            chunks.append((tuple(forms),frozenset(books)))
        forms,books,chars=[],set(),0
    for book in xml.iter("book"):
        for segment in book.iter("segment"):
            if segment.get("type")!="biblical" or segment.get("var") is not None:
                continue
            for token in segment.findall("token"):
                form=normalize_gothic(token.findtext("form"))
                if not valid(form):
                    flush()
                    continue
                if chars+len(form)>100:
                    flush()
                forms.append(form)
                chars+=len(form)
                books.add(book.attrib["id"])
            flush()
    with corpus.open(encoding="utf-8",newline="") as src:
        reader=csv.reader(src,delimiter="\t")
        headers=next(reader)
        sid,col=(headers.index(k) for k in ("sentence_idx","lost_token"))
        audited=[(int(k),tuple(r[col].split(";")[1] for r in rows))
                 for k,rows in itertools.groupby(reader,lambda r:r[sid])]
    assert len(chunks)==len(audited)==3879
    assert all(index==j and shipped==forms for j,((index,shipped),(forms,_))
               in enumerate(zip(audited,chunks))),"XML / checkpoint corpus surface mismatch"
    surfaces=collections.defaultdict(set)
    for forms,books in chunks:
        surfaces["".join(forms)].update(books)
    return {s:frozenset(bs) for s,bs in surfaces.items()}, chunks


def contexts(surface):
    prefix="\x02\x02"+surface
    for i,char in enumerate(surface):
        yield prefix[i:i+2],char


class SkipPrior:
    """Leave-one-book-out additive-smoothed trigram minus its training mean log-p."""
    def __init__(self,chunks,surface_books,alphabet):
        self.surface_books=surface_books
        self.alphabet=frozenset(alphabet)
        self.fold={}
        self.stats={}
        for book in sorted({b for _,bs in chunks for b in bs}):
            counts=collections.Counter()
            for forms,bs in chunks:
                surface="".join(forms)
                # Whole surface duplicates of evaluation books are absent from this fit.
                if book not in surface_books[surface]:
                    counts.update(contexts(surface))
            totals=collections.Counter()
            for (ctx,_),count in counts.items():
                totals[ctx]+=count
            n=sum(counts.values())
            assert n>0 and all(c in self.alphabet for _,c in counts)
            z=sum(v*self.logp(counts,totals,key) for key,v in counts.items())/n
            self.fold[book]=(counts,totals,z)
            self.stats[book]={"background_characters":n,"background_mean_logp":z}
    def logp(self,counts,totals,key):
        return math.log((counts[key]+ALPHA)/(totals[key[0]]+ALPHA*len(self.alphabet)))
    def offsets(self,surface):
        books=self.surface_books[surface]
        if len(books)!=1:
            return None,None
        book,=books
        counts,totals,z=self.fold[book]
        return book,[self.logp(counts,totals,key)-z for key in contexts(surface)]


def viterbi_exact_count(skips, spans, nspans):
    """Maximize log scores for ordered, disjoint inclusive spans at a fixed count."""
    n=len(skips)
    endings=collections.defaultdict(list)
    for (s,e),value in sorted(spans.items()):
        if not (0<=s<=e<n and math.isfinite(value)):
            raise ValueError("invalid span")
        endings[e+1].append((s,value))
    scores=[[float("-inf")]*(nspans+1) for _ in range(n+1)]
    prev=[[None]*(nspans+1) for _ in range(n+1)]
    scores[0][0]=0.
    for e in range(1,n+1):
        for k in range(nspans+1):
            best=scores[e-1][k]+skips[e-1]
            path=(e-1,k,False)
            if k:
                for s,w in endings[e]:
                    score=scores[s][k-1]+w
                    if score>best:
                        best,path=score,(s,k-1,True)
            scores[e][k]=best
            prev[e][k]=path
    if not math.isfinite(scores[n][nspans]):
        raise ValueError("native span budget infeasible")
    e,k=n,nspans
    chosen=[]
    while e:
        s,j,span=prev[e][k]
        if span:
            chosen.append((s,e-1))
        e,k=s,j
    assert k==0 and len(chosen)==nspans
    return scores[n][nspans],tuple(reversed(chosen))


def score_path(skips,spans,path):
    assert all(a[1]<b[0] for a,b in zip(path,path[1:]))
    covered={i for s,e in path for i in range(s,e+1)}
    return sum(spans[p] for p in path)+sum(s for i,s in enumerate(skips) if i not in covered)


def selftest():
    # Exhaustive oracle and deterministic tie rule implemented independently.
    import random
    rng=random.Random(2)
    for _ in range(50):
        skips=[rng.randint(-5,0) for _ in range(6)]
        spans={(s,e):rng.randint(-6,0) for s in range(6) for e in range(s,min(s+2,6))}
        for k in (0,1,2,3):
            oracle=max(score_path(skips,spans,c) for c in itertools.combinations(spans,k)
                       if all(a[1]<b[0] for a,b in zip(c,c[1:])))
            score,path=viterbi_exact_count(skips,spans,k)
            assert score==oracle==score_path(skips,spans,path)
    spans={(0,0):0.,(1,1):0.}
    assert viterbi_exact_count((-3.,0.),spans,1)[1]==((0,0),)
    assert viterbi_exact_count((0.,-3.),spans,1)[1]==((1,1),)
    chunks=[(("aab",),frozenset("1")),(("bba",),frozenset("2")),
            (("aaa",),frozenset("12")),(("aab",),frozenset("2"))]
    mapping={"aab":frozenset("12"),"bba":frozenset("2"),"aaa":frozenset("12")}
    # add one unambiguous train-only surface for the second fold.
    chunks.append((("abb",),frozenset("1"))); mapping["abb"]=frozenset("1")
    p=SkipPrior(chunks,mapping,"ab")
    assert p.stats["1"]["background_characters"]==3
    assert p.stats["2"]["background_characters"]==3
    assert p.offsets("aab")== (None,None)
    assert len(p.offsets("abb")[1])==3
    print("BACKGROUND_SYNTHETIC_PASS",flush=True)


if __name__=="__main__":
    selftest()
