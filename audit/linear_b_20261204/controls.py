"""Independent controls for the production decision path. All words and labels are synthetic."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from frozen_flow.decide import decide
from frozen_flow.score import evaluate, full_metrics
from mit2019.run import build_model


def decoder_tests():
    n = 13
    forms = [[chr(97 + j)] for j in range(n + 2)]
    words = ["source_%02d" % j for j in range(n)]
    labels = {word: ["target_%02d" % ((5 * j + 3) % n)] for j, word in enumerate(words)}
    aliases = [["target_%02d" % j] for j in range(len(forms))]
    aliases[-1].append("last_alias")
    axes = dict(words=words, forms=forms, aliases=aliases)
    raw = np.full((len(words), len(forms)), -22.)
    for j in range(n):
        raw[j, (5 * j + 3) % n] = 0.
    methods, _ = decide(raw, axes, n, 17)
    metrics = evaluate(methods, labels, n)
    assert all(m["hits"][1] == n for m in metrics["full"].values())
    assert metrics["comparison_on_same_words"]["global_flow"]["hits"] == n
    perm = np.random.RandomState(43).permutation(len(forms))
    shuffled = dict(words=words, forms=[forms[j] for j in perm], aliases=[aliases[j] for j in perm])
    mixed, _ = decide(raw[:, perm], shuffled, n, 17)
    assert evaluate(mixed, labels, n)["full"]["lexical"]["hits"][1] == n
    wrong, _ = decide(raw[:, perm], axes, n, 17)
    bad = evaluate(wrong, labels, n)["full"]["lexical"]["hits"][1]
    assert bad < n
    try:
        decide(raw.T, axes, n, 17)
    except ValueError:
        pass
    else:
        raise AssertionError("Transposed rectangular matrix accepted")
    boundary = {str(rank): [str(i) for i in range(1, 12)] for rank in [1, 5, 6, 10, 11]}
    target = {word: {word} for word in boundary}
    boundary["abstain"] = []
    target["abstain"] = {"1"}
    threshold = full_metrics(boundary, target)
    assert threshold["hits"] == {1: 1, 5: 2, 10: 4} and threshold["n"] == 6
    # Row constants preserve rankings under row normalization.
    shifted, _ = decide(raw + np.arange(n)[:, None] * 7., axes, n, 17)
    assert shifted == methods
    return dict(oracle_n=n, lexical_hits=n, edit_hits=n, flow_hits=n,
                shuffled_columns_synchronized=n, unsynchronized_hits=bad,
                threshold_hits=threshold["hits"], threshold_denominator=threshold["n"])


def native_tests(work):
    from xib.model.extract_model import Costs, DELETE_ID
    from dev_misc import g
    args = SimpleNamespace(out=work, band=20, threads=2, seed=17, edit_penalty=3.5, norm_ratio=.2)
    model, _, _, _, _ = build_model(args, ["𐀀𐀁", "𐀁𐀀"], ["αβα", "βαβα", "ασα"])
    assert g.one2two and DELETE_ID == 0
    # One sign for each combination of four onsets and four vowels.
    n = 16
    words = ["x%02d" % i for i in range(n)]
    spell = ["y%02d" % i for i in range(n)]
    gold = {w: [s] for w, s in zip(words, spell)}
    spans = SimpleNamespace(starts=torch.zeros(n, dtype=torch.long).rename("viable"),
                            lengths=torch.ones(n, dtype=torch.long).rename("viable"),
                            unit_id_seqs=torch.arange(1, n + 1)[:, None].rename("viable", "len_w"))
    def run(sub, forms):
        # Supply normalized synthetic emissions with logits, including DELETE.
        cost = -sub.log_softmax(dim=2)
        subcost = cost.rename("vocab", "length", "lost_unit")
        inscost = (cost + 3.5).rename("vocab", "length", "lost_unit")
        lens = torch.full((n,), len(forms[0]), dtype=torch.long).rename("vocab")
        raw = model._get_matches(Costs(subcost, inscost, None), spans, lens).ll.rename(None).T.numpy()
        methods, _ = decide(raw, dict(words=words, forms=forms, aliases=[[s] for s in spell]), n, 17)
        r = evaluate(methods, gold, n)["full"]["lexical"]["hits"]
        return dict(hits=r, mean_ties=float((np.abs(raw-raw.max(1,keepdims=True)) < 1e-5).sum(1).mean()))
    with torch.no_grad():
        atom = torch.full((n, 1, n + 1), -20.)
        for j in range(n):
            atom[j, 0, j+1] = 0.
        atomic = run(atom, [["unit%02d" % i] for i in range(n)])
        assert atomic["hits"][1] == n
        emission = torch.full((n, 2, n + 1), -20.)
        forms = []
        for j in range(n):
            c, v = divmod(j, 4)
            forms.append(["C%d" % c, "V%d" % v])
            emission[j, :, 0] = 0.
            for z in range(n):
                onset, vowel = divmod(z, 4)
                if onset == c:
                    emission[j, 0, z+1] = 0.
                if vowel == v:
                    emission[j, 1, z+1] = 0.
        cv = run(emission, forms)
        assert cv["hits"][1] < n
        # Matched intervention in this process only. Both graphs see the same
        # logit for deletion, the same normalized emissions and the same labels.
        from xib.model.extract_model import ExtractModelV2
        from syllabic_alignment import install
        costly_delete = emission.clone()
        costly_delete[:, :, 0] = -3.
        native_costly = run(costly_delete, forms)
        with patch.object(ExtractModelV2, "_get_matches", ExtractModelV2._get_matches):
            install("lag2_reverse", weight=0.)
            paired_equal = run(emission, forms)
            paired_costly = run(costly_delete, forms)
    return dict(one_unit_per_sign=atomic, two_context_free_units_per_sign=cv,
                native_delete_logit_minus3=native_costly,
                two_known_one_sign_equal_delete=paired_equal,
                two_known_one_sign_delete_logit_minus3=paired_costly,
                one2two=g.one2two, use_softmin=g.use_softmin, choices=n)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        results = dict(decoder=decoder_tests(), native=native_tests(Path(tmp)))
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
