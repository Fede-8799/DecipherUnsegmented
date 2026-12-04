"""Fixed-weight, dev-only counterfactual for the repository's existing reverse alignment edge."""
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mit2019.run import prepare_model
from prepare_dev import DEV_LABELS


def frozen(root, archive):
    if archive:
        with zipfile.ZipFile(root / "artifacts" / (str(archive) + ".zip")) as z:
            return json.loads(z.read("axes.json")), np.load(io.BytesIO(z.read("raw.npy")), allow_pickle=False)
    path = root / "milestone-2650"
    return json.loads((path / "axes.json").read_bytes()), np.load(path / "raw.npy", allow_pickle=False)


def scores(model, identity, axes, mask, costs):
    words = axes["words"]
    chars = identity["source_charset"]
    out = np.full(mask.shape, -np.inf)
    eligible = [i for i, w in enumerate(words) if set(w) <= set(chars)]
    assert eligible == list(np.flatnonzero(mask.any(axis=1)))
    for start in range(0, len(eligible), 4):
        indices = eligible[start:start + 4]
        rows = [torch.tensor([chars.index(c) for c in words[i]]) for i in indices]
        lens = torch.tensor([len(r) for r in rows])
        spans = SimpleNamespace(starts=torch.zeros_like(lens).rename("viable"), lengths=lens.rename("viable"),
                                unit_id_seqs=torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).rename("viable", "len_w"))
        raw = model._get_matches(costs, spans, model.vocab.vocab_length).ll.rename(None).T.numpy()
        out[indices] = np.where(raw > -9999., raw, -np.inf)
    return out


def summarize(raw, axes, labels):
    ranks, lens = [], []
    for i in np.flatnonzero(np.isfinite(raw).any(1)):
        js = np.flatnonzero(np.isfinite(raw[i]))
        order = js[np.argsort(-raw[i, js], kind="stable")]
        ranked = [s for j in order for s in axes["aliases"][j]]
        refs = set(labels[axes["words"][i]])
        ranks.append(next(k for k, s in enumerate(ranked, 1) if s in refs))
        lens.append(len(axes["forms"][order[0]]))
    return dict(hits={k: sum(r <= k for r in ranks) for k in (1, 5, 10)}, denominator=len(labels),
                eligible=len(ranks), median_rank=float(np.median(ranks)), mean_top1_length=float(np.mean(lens)))


def main(root, output):
    from syllabic_alignment import install
    from xib.model.extract_model import ExtractModelV2
    results, model = [], None
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        for arm, aid, reference in [("D", 15852854865, 15853922058), ("lag1", 15853859688, None)]:
            with zipfile.ZipFile(root/"artifacts"/(str(aid)+".zip")) as z:
                cp = z.read("checkpoint.pt")
                assert hashlib.sha256(cp).hexdigest() == json.loads(z.read("status.json"))["checkpoint_sha256"]
            state = torch.load(io.BytesIO(cp), map_location="cpu")
            identity = state["identity"]
            if model is None:
                args = {k: identity[k] for k in ("seed", "threads", "band", "edit_penalty", "norm_ratio")}
                model, _, _, actual = prepare_model(SimpleNamespace(blind=root/"sample10", out=Path(tmp), **args))
            assert actual == identity
            model.load_state_dict(state["trainer"]["model"], strict=True)
            model.eval()
            axes, original = frozen(root, reference)
            assert axes["aliases"] == identity["greek_aliases"] and list(map(tuple, axes["forms"])) == identity["ipa_forms"]
            representation = model._get_repr(SimpleNamespace(known_vocab=model.vocab))
            costs = model._get_costs(model.vocab.indexed_segments, representation)
            mask = np.isfinite(original)
            base = scores(model, identity, axes, mask, costs)
            assert np.array_equal(np.isfinite(base), mask)
            difference = float(np.max(np.abs(base[mask] - original[mask])))
            assert np.allclose(base[mask], original[mask], atol=.002, rtol=.0001), difference
            with patch.object(ExtractModelV2, "_get_matches", ExtractModelV2._get_matches):
                install("lag2_reverse", weight=0.)
                intervention = scores(model, identity, axes, mask, costs)
            words_eligible = mask.any(axis=1)
            top1_agreement = int((base[words_eligible].argmax(1) == original[words_eligible].argmax(1)).sum())
            assert top1_agreement == int(words_eligible.sum())
            # All candidate scores, masks, weights and axes are fixed before attaching dev labels.
            labels_bytes = (root/"dev-labels.json").read_bytes()
            assert hashlib.sha256(labels_bytes).hexdigest() == DEV_LABELS
            labels = json.loads(labels_bytes)
            results.append(dict(arm=arm, checkpoint=hashlib.sha256(cp).hexdigest(), step=state["trainer"]["updates"],
                                n_top1_replayed=top1_agreement, max_abs_baseline_error=difference,
                                native=summarize(base, axes, labels), reverse_edge=summarize(intervention, axes, labels)))
    output.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
