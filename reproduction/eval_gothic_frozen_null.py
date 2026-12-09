"""Frozen Figure 4b lexical randomization, no training. Original evaluator is retained."""
import os
from pathlib import Path
import textwrap

original=Path(__file__).with_name("run_gothic_fig4b_original_config_replicas.py")
source=original.read_text()
begin=source.index("    def evaluate():")
end=source.index("    def run(dl_reg):",begin)
replacement=r'''
def evaluate():
    import random, itertools, collections
    from xib.aligned_corpus.ipa_sequence import IpaSequence
    assert a.mode=="eval" and trainer.global_step==3000 and g.inference_mode=="old"
    model=manager.model
    model.eval()
    set_argument("cut_off",[-math.log(t) for t in THRESHOLDS],_force=True)
    v=model.vocab
    assert not g.use_vc_oracle
    old_tensor=v.indexed_segments.clone()
    old_words=list(v.vocab)
    lengths=list(map(len,old_words))
    real=[tuple(row[:n]) for row,n in zip(old_tensor.rename(None).cpu().tolist(),lengths)]
    real_set=set(real)
    assert len(real_set)==len(real)
    id2unit={}
    for ids,w in zip(real,old_words):
        for i,u in zip(ids,w.units):
            if i in id2unit: assert id2unit[i]==u
            else: id2unit[i]=u
    saved_weights={k:t.detach().clone() for k,t in model.state_dict().items()}
    def hist(rows):
        return (collections.Counter(map(len,rows)),
                collections.Counter(x for w in rows for x in w),
                collections.Counter(p for w in rows for p in zip((-1,)+w,w+(-2,))))
    h=hist(real)
    pilot=os.environ.get("PILOT")=="1"
    block=int(os.environ.get("NULL_BLOCK","0"))
    refdir=Path(os.environ["REAL_CURVES"]).resolve()
    expected=[json.loads((refdir/f"eval-{i}"/"curve.json").read_text()) for i in (0,1)]
    assert all(x["reference"]==a.reference and x["seed"]==a.seed and x["initial_cost"]==a.initial_cost and x["step"]==3000 for x in expected)
    assert all(x["manifest_sha"]==key["manifest_sha"] for x in expected)
    real_counts={str(t):sum(x["covered"][str(t)] for x in expected) for t in THRESHOLDS}
    assert sum(x["characters"] for x in expected)==245798
    def make_control(index):
        # Same controls across all model seeds/costs for a given language.
        rng=random.Random(int.from_bytes(hashlib.sha256(f"gothic-null-v1:{a.reference}:{index}".encode()).digest()[:8],"big"))
        rows=real.copy(); occupied=set(rows); accepted=0
        # Swap suffixes of equal length after a shared unit, or prefixes
        # of equal length before a shared unit. All lengths, unigrams,
        # bigrams (including boundary symbols) are conserved exactly.
        for sweep in range(35):
            order=list(range(len(rows)));rng.shuffle(order)
            direction=sweep%2
            for cut in rng.sample(range(1,max(lengths)),max(lengths)-1):
                groups=collections.defaultdict(list)
                for i in order:
                    w=rows[i]
                    if len(w)<=cut:continue
                    if direction==0: groups[(len(w)-cut,w[cut-1])].append(i)
                    else: groups[(cut,w[cut])].append(i)
                for group in groups.values():
                    rng.shuffle(group)
                    for i,j in zip(group[::2],group[1::2]):
                        x,y=rows[i],rows[j]
                        if direction==0:
                            ci,cj=cut,cut
                            nx,ny=x[:ci]+y[cj:],y[:cj]+x[ci:]
                        else:
                            nx,ny=y[:cut]+x[cut:],x[:cut]+y[cut:]
                        if nx==x or ny==y or nx==ny:continue
                        if nx in real_set or ny in real_set:continue
                        if nx in occupied or ny in occupied:continue
                        occupied.remove(x);occupied.remove(y)
                        occupied.add(nx);occupied.add(ny)
                        rows[i],rows[j]=nx,ny;accepted+=1
        assert [len(w) for w in rows]==lengths and len(occupied)==len(real)
        assert hist(rows)==h
        overlap=len(occupied&real_set)
        assert accepted>0 and overlap<len(real)
        return rows,dict(index=index,accepted_swaps=accepted,original_overlap=overlap,
                         vocabulary_size=len(real),novel_fraction=1-overlap/len(real),
                         digest=hashlib.sha256(json.dumps(sorted(rows),separators=(",",":")).encode()).hexdigest(),
                         exact_length_unigram_bigram=True)
    def install(rows):
        if rows is None:
            v.indexed_segments=old_tensor
            v.vocab=old_words
        else:
            mat=old_tensor.rename(None).clone()
            for i,w in enumerate(rows):
                mat[i,:len(w)]=torch.tensor(w,dtype=mat.dtype,device=mat.device)
            v.indexed_segments=mat.rename(*old_tensor.names)
            v.vocab=[IpaSequence(old_words[i].lang,units=[id2unit[u] for u in w]) for i,w in enumerate(rows)]
            assert len(set(v.vocab))==len(real)
        manager.evaluator.vocab=v.vocab
    def score(rows):
        install(rows)
        counts={str(t):0 for t in THRESHOLDS};den=0;seen=0
        batch_counts={}
        with torch.no_grad():
            for bi,batch in enumerate(manager.evaluator.dl):
                if pilot and bi>=4:break
                assert batch.known_vocab is v
                manager.evaluator.cut_off=math.log(THRESHOLDS[0])
                ret=model(batch)
                den+=int(batch.lengths.sum().item());seen+=batch.batch_size
                for t in THRESHOLDS:
                    manager.evaluator.cut_off=math.log(t)
                    decoded=model._prepare_return(batch,ret.extracted,ret.costs,ret.emb_repr)
                    records=manager.evaluator._get_annotations_for_batch(decoded,batch)
                    n=0
                    for ri,record in enumerate(records):
                        covered=set()
                        for match in record.top_matched:
                            span,=match.hypothesis.segments[0].single_segments
                            conf=math.exp(match.raw_avg_char_log_prob)
                            assert math.isfinite(conf)
                            if conf+1e-7>=t:covered.update(range(span.start,span.end+1))
                        assert len(covered)<=len(record.pred)
                        n+=len(covered)
                    counts[str(t)]+=n;batch_counts[(bi,t)]=n
                if bi%50==0:print("NULL_EVAL_PROGRESS",a.reference,block,bi,den,flush=True)
        assert den>0 and all(0<=x<=den for x in counts.values())
        if not pilot:assert den==245798 and seen==3879
        return counts,den,seen,batch_counts
    if pilot or block==0:
        counts,den,seen,bc=score(None)
        if pilot:
            # The original artifact stores every selected span with its
            # global batch index. Compare exactly on the four replayed batches.
            cov=collections.defaultdict(set)
            for shard in (0,1):
                with (refdir/f"eval-{shard}"/"decoded-spans.jsonl").open() as f:
                    for line in f:
                        rec=json.loads(line)
                        if rec["batch"]<4:
                            cov[(rec["batch"],rec["threshold"],rec["row"])].update(range(rec["start"],rec["end"]+1))
            for (bi,t),n in bc.items():
                assert n==sum(len(s) for (b,th,row),s in cov.items() if b==bi and th==t),(bi,t,n)
        else:
            assert counts==real_counts,(counts,real_counts)
        print("REAL_REPLAY_GATE_PASS",a.reference,a.seed,a.initial_cost,den,counts,flush=True)
    indices=[0] if pilot else list(range(block*4,block*4+4))
    results=[]
    for index in indices:
        rows,meta=make_control(index)
        print("NULL_LEXICON_GATE",json.dumps(meta),flush=True)
        counts,den,seen,_=score(rows)
        results.append(dict(**meta,characters=den,chunks=seen,covered=counts))
        print("NULL_CONTROL_COMPLETE",index,counts,flush=True)
        write(a.out/"null-results.json",dict(**key,step=3000,pilot=pilot,block=block,real_covered=real_counts,controls=results))
    install(None)
    assert all(torch.equal(t,saved_weights[k]) for k,t in model.state_dict().items())
    assert trainer.global_step==3000
    write(a.out/"null-results.json",dict(**key,step=3000,pilot=pilot,block=block,real_covered=real_counts,controls=results,weights_unchanged=True,real_replayed=pilot or block==0))
    print("FROZEN_NULL_GATE_PASS",a.reference,a.seed,a.initial_cost,block,flush=True)
'''
# The script retains the pinned initialisation and strict checkpoint restore.
# Replace the evaluation only; reject all non-evaluation command lines.
assert "--mode" in __import__("sys").argv and __import__("sys").argv[__import__("sys").argv.index("--mode")+1]=="eval"
source=source[:begin]+textwrap.indent(textwrap.dedent(replacement).strip()+"\n","    ")+source[end:]
exec(compile(source,str(original),"exec"),globals())
