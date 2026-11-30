"""Fail-closed input gate and deterministic 10% sentence sampler for xib/tacl.

Only use an independently provenance-verified, aligned Gothic TSV. A raw Bible
or a reconstructed list is not interchangeable with the paper's data.
The full known-language vocabulary is retained. No gold fields are added.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from collections import defaultdict

REQUIRED = {'sentence_idx','word_idx','lost_token','lost_lemma',
            'known_tokens','known_lemmas','lost_stems','known_stems'}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--vocab', type=Path, required=True)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--vocab-sha256', required=True)
    p.add_argument('--provenance', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261130)
    a = p.parse_args()
    for path, expected in [(a.corpus,a.corpus_sha256),(a.vocab,a.vocab_sha256)]:
        if not path.is_file() or digest(path) != expected.lower():
            raise SystemExit(f'Missing file or SHA256 mismatch: {path}')
    if not a.provenance.strip() or not a.vocab.read_text(encoding='utf8').strip():
        raise SystemExit('Missing provenance or vocabulary')
    groups = defaultdict(list)
    with a.corpus.open(encoding='utf8',newline='') as f:
        reader = csv.DictReader(f,delimiter='\t')
        fields = reader.fieldnames or []
        if not REQUIRED.issubset(fields):
            raise SystemExit(f'Missing aligned TSV columns: {sorted(REQUIRED-set(fields))}')
        for row in reader:
            if not row['lost_token'] or not row['sentence_idx'] or not row['word_idx']:
                raise SystemExit('Invalid row: missing token or sentence/word index')
            groups[row['sentence_idx']].append(row)
    if len(groups) < 10:
        raise SystemExit('At least 10 sentence groups required')
    for s, rows in groups.items():
        ids=[int(r['word_idx']) for r in rows]
        if len(set(ids))!=len(ids):
            raise SystemExit(f'Duplicate word indices in sentence {s}')
    ids=sorted(groups,key=lambda i:int(i))
    n=max(1, round(len(ids)*0.10))
    selected=set(random.Random(a.seed).sample(ids,n))
    a.out.mkdir(parents=True,exist_ok=False)
    for name, group_ids in [('train_10pct.tsv',selected),('heldout_90pct.tsv',set(ids)-selected)]:
        with (a.out/name).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
            writer.writeheader()
            for s in ids:
                if s in group_ids:
                    writer.writerows(sorted(groups[s],key=lambda r:int(r['word_idx'])))
    manifest=dict(provenance=a.provenance,seed=a.seed,corpus_sha256=digest(a.corpus),
      vocabulary_sha256=digest(a.vocab),total_sentences=len(ids),train_sentences=n,
      train_fraction=n/len(ids),total_rows=sum(map(len,groups.values())),
      train_rows=sum(len(groups[s]) for s in selected),
      train_sha256=digest(a.out/'train_10pct.tsv'),
      heldout_sha256=digest(a.out/'heldout_90pct.tsv'),
      note='Sampling by sentence, not token; heldout evaluation requires separate audited adapter.')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':
    main()
