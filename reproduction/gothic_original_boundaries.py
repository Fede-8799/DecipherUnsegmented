"""Original word boundaries, with no gold root information in candidate construction."""
import collections
from unittest.mock import patch
import torch
from dev_misc import g
from xib.model.span_proposer import ViableSpans
import xib.model.extract_model as extract
from gothic_span_pilot_eval import K

def boundaries(sentence):
    words = [word.lost_token.form for word in sentence.words]
    end = 0
    spans = []
    for word in words:
        assert word and not any(c.isspace() for c in word)
        spans.append((end, end+len(word)-1))
        end += len(word)
    assert "".join(words) == sentence.to_unsegmented(
        is_lost_ipa=False,is_known_ipa=True,annotated=False).content
    return spans

def proposals(unit_ids, lengths, sentences):
    dev=unit_ids.device
    spans=[boundaries(s) for s in sentences]
    n=int(lengths.max().item())
    max_word=max(10,max(e-s+1 for row in spans for s,e in row))
    b=len(spans)
    mask=torch.zeros((b,n,max_word),dtype=torch.bool,device=dev)
    expected=[]
    for i,row in enumerate(spans):
        assert row and row[-1][1]+1==int(lengths[i].item())
        for s,e in row:
            mask[i,s,e-s]=True
            expected.append((i,s,e-s))
    coords=mask.nonzero()
    assert coords.cpu().tolist()==[list(x) for x in expected]
    bi,starts,li=coords.unbind(1)
    ends=starts+li
    lens=li+1
    wordpos=(starts[:,None]+torch.arange(max_word,device=dev)[None,:]).clamp(max=n-1)
    units=unit_ids.rename(None)[bi[:,None],wordpos]
    sc=torch.arange(n,device=dev)[None,:,None].expand(b,n,max_word)
    lc=torch.arange(1,max_word+1,device=dev)[None,None,:].expand(b,n,max_word)
    names=('batch','len_s','len_e')
    return ViableSpans(mask.rename(*names),bi.rename('viable'),starts.rename('viable'),
        ends.rename('viable'),lens.rename('viable'),units.rename('viable','len_w'),
        sc.rename(*names),(sc+lc-1).rename(*names),lc.rename(*names))

class Bounds:
    def __init__(self, original, maximum):
        self.original=original
        self.min_word_length=1
        self.max_word_length=maximum
    def __getattr__(self,name):
        return getattr(self.original,name)

def install_training_mask(model):
    orig=model.forward
    original_bias=model.span_bias.forward
    def forward(batch):
        if not model.training:
            # Native evaluator is a separate, explicitly labelled unmasked diagnostic.
            return orig(batch)
        fixed=proposals(batch.unit_id_seqs,batch.lengths,batch.sentences)
        maximum=fixed.viable.size('len_e')
        bias=original_bias(True)
        assert g.bias_mode=='fixed'
        constant=bias[g.min_word_length]
        def fixed_bias(is_span):
            return {n:constant for n in range(1,maximum+1)} if is_span else original_bias(False)
        with patch.object(extract,'g',Bounds(g,maximum)), \
             patch.object(model.span_proposer,'forward',lambda *a: fixed), \
             patch.object(model.span_bias,'forward',fixed_bias):
            ret=orig(batch)
        assert torch.equal(ret.extracted.viable_spans.viable.rename(None),fixed.viable.rename(None))
        return ret
    model.forward=forward

def smoke(model,batch):
    model.train()
    ret=model(batch)
    allowed=proposals(batch.unit_id_seqs,batch.lengths,batch.sentences).viable.rename(None)
    assert torch.equal(allowed,ret.extracted.viable_spans.viable.rename(None))
    raw=ret.extracted.matches.raw_ll.rename(None)
    assert torch.all(raw[~allowed]<-9999)
    loss=ret.ctc_return.expected_avg_log_probs.rename(None).sum()
    assert torch.isfinite(loss)
    grads=torch.autograd.grad(loss,[p for p in model.parameters() if p.requires_grad],allow_unused=True)
    assert all(x is None or torch.isfinite(x).all() for x in grads)
    assert any(x is not None and x.abs().sum()>0 for x in grads)
    print("ORIGINAL_BOUNDARY_TRAIN_SMOKE_PASS",int(allowed.sum()),flush=True)

def observe_fixed(model, records, ret, batch, vocab, minimum, counts, rows):
    fixed=proposals(batch.unit_id_seqs,batch.lengths,batch.sentences)
    # Same costs and same original alignment DP, including its diagonal band.
    scores=model._get_matches(ret.costs,fixed,batch.known_vocab.vocab_length).ll.rename(None).t().cpu()
    assert scores.shape==(int(fixed.lengths.numel()),633)
    raw=ret.extracted.matches.raw_ll.rename(None).cpu()
    viable=ret.extracted.viable_spans.viable.rename(None).cpu()
    vmap={v:i for i,v in enumerate(vocab)}
    assert len(vmap)==633
    coords=list(zip(fixed.batch_indices.rename(None).tolist(),fixed.starts.rename(None).tolist(),fixed.ends.rename(None).tolist()))
    valid=torch.isfinite(scores)&(scores>-9999.0)
    order=torch.argsort(scores.masked_fill(~valid,float('-inf')),descending=True,stable=True)
    pools=[{} for _ in records]
    for j,(i,s,e) in enumerate(coords):
        length=e-s+1
        if minimum<=length<=g.max_word_length:
            ref=raw[i,s,length-minimum]
            assert torch.equal(valid[j],torch.isfinite(ref)&(ref>-9999.0))
            assert torch.allclose(scores[j][valid[j]],ref[valid[j]],rtol=1e-5,atol=2e-4)
            counts['matched_original_score_spans']+=1
        count=int(valid[j].sum())
        counts['word_spans']+=1
        counts['finite_pairs']+=count
        counts['no_finite_candidate']+=int(count==0)
        counts['outside_original_length_range']+=int(not minimum<=length<=g.max_word_length)
        ranked=order[j,:min(10,count)].tolist()
        pools[i][(s,e)]=ranked
        for k in K:
            counts['fixed_emitted_at_'+str(k)]+=min(k,count)
    # Count the competing Audit C budget, before looking at any reference labels.
    for i,record in enumerate(records):
        n=int(batch.lengths[i].item())
        starts=sorted({s.start+d for p in record.pred.segments for s in p.single_segments
                       for d in (-1,0,1) if 0<=s.start+d<n})
        for s in starts:
            js=[j for j in range(raw.shape[2]) if s+j+minimum<=n and bool(viable[i,s,j])]
            if not js: continue
            r=raw[i,s,js]
            nc=int((torch.isfinite(r)&(r>-9999.0)).sum())
            counts['C_finite_pairs']+=nc
            for k in K: counts['C_emitted_at_'+str(k)]+=min(k,nc)
        for j,gold in enumerate(record.gold.segments):
            key=(gold.full_form_start,gold.full_form_end)
            assert key in pools[i],("gold word absent from source boundaries",key)
            ids={vmap[v] for v in gold.aligned_contents if v in vmap}
            rank=next((r for r,v in enumerate(pools[i][key],1) if v in ids),0)
            counts['gold']+=1
            for k in K: counts[k]+=int(0<rank<=k)
            rows.append({'sentence':str(record.gold.segmented_content),'occurrence':j,
                         'word_span':key,'fixed_rank':rank,
                         'emitted':len(pools[i][key])})

def fixed_summary(counts):
    assert counts['gold']==7066 and counts['word_spans']==47729,dict(counts)
    return {'scope':'training corpus, original word boundaries; not held-out',
            'candidate_vocabulary':633,'attempted_word_root_pairs':47729*633,
            'metrics':{f'A@{k}':{'matches':counts[k],'eligible_gold':counts['gold'],
                       'accuracy':counts[k]/counts['gold']} for k in K},
            'budgets':{str(k):v for k,v in counts.items() if isinstance(k,str)}}
