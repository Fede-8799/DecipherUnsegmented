"""Blind audit C: candidate generation precedes all use of labels."""
import torch
K = (1, 5, 10)

def top_pairs(matrix, lengths, minimum, start, indices, normalized):
    ix = list(indices)
    raw = matrix[start, ix, :]
    valid = torch.isfinite(raw) & (raw > -9999.0)
    scores = raw / lengths if normalized else raw
    scores = scores.masked_fill(~valid, float("-inf")).reshape(-1)
    order = torch.argsort(scores, descending=True, stable=True)
    ties = {k:len(order)>k and bool(torch.isfinite(scores[order[k-1]]))
             and bool(scores[order[k-1]]==scores[order[k]]) for k in K}
    pairs = []
    for j in order[:10].tolist():
        if torch.isfinite(scores[j]):
            p,v = divmod(j,matrix.shape[-1])
            pairs.append((start,start+ix[p]+minimum-1,v))
    return pairs,ties

def rank_for(pool, spans, ids, exact=False):
    return min((rank for start,end in spans
        for rank,(s,e,v) in enumerate(pool.get(start,([],{}))[0],1)
        if s==start and (e==end if exact else e<=end) and v in ids),default=0)

def observe_blind_c(records, ret, batch, vocab, minimum, counts):
    raw = ret.extracted.matches.raw_ll.rename(None).cpu()
    viable = ret.extracted.viable_spans.viable.rename(None).cpu()
    vmap = {v: i for i, v in enumerate(vocab)}
    for i, record in enumerate(records):
        n = int(batch.lengths[i].item())
        starts = sorted({span.start + delta for prediction in record.pred.segments
                         for span in prediction.single_segments for delta in (-1, 0, 1)
                         if 0 <= span.start + delta < n})
        pool = {}
        for s in starts:
            indices = [j for j in range(raw.shape[2]) if s+j+minimum <= n and bool(viable[i,s,j])]
            if indices:
                pool[s] = top_pairs(raw[i], None, minimum, s, indices, False)
        for gold in record.gold.segments:
            spans = [(s.start, s.end) for s in gold.single_segments]
            ids = {vmap[v] for v in gold.aligned_contents if v in vmap}
            rank = rank_for(pool, spans, ids)
            counts['gold'] += 1
            for k in K:
                counts[k] += int(0 < rank <= k)
