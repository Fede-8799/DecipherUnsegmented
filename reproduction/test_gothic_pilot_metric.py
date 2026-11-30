from types import SimpleNamespace

import torch

from run_gothic_pilot import count_prefix_hits
from xib.aligned_corpus.corpus import Segment, SingleSegment
from xib.aligned_corpus.ipa_sequence import IpaSequence


def test_prefix_top_k_ranks_within_decoded_spans_and_uses_gold_denominator():
    vocab = [IpaSequence("pgm", raw) for raw in ("bada", "bala", "dara", "mata", "lama", "rata")]

    def segment(start, end, reference):
        return Segment([SingleSegment(start, end, "pata")], {vocab[reference]})

    records = [SimpleNamespace(
        pred=SimpleNamespace(segments=[segment(0, 3, 0), segment(4, 8, 0), segment(9, 12, 0)]),
        gold=SimpleNamespace(segments=[segment(0, 4, 5), segment(4, 7, 0),
                                      segment(9, 12, 0), segment(13, 16, 0)]))]
    scores = torch.full((1, 17, 2, len(vocab)), -9999.9)
    scores[0, 0, 0] = torch.tensor([-1., -2., -3., -4., -5., -6.])
    scores[0, 4, 1, 0] = -1.
    scores[0, 9, 0, 0] = -1.
    counts = {"gold": 0, 1: 0, 5: 0, 10: 0}
    count_prefix_hits(records, scores, vocab, 4, (1, 5, 10), counts)
    assert counts == {"gold": 4, 1: 1, 5: 1, 10: 2}
