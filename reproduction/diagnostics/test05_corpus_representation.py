"""Audit the actual Lineare B adapter and native IPA/ID pipeline without training."""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from dev_misc import g
from dev_misc.devlib import get_array
from xib.aligned_corpus.corpus import AlignedSentence, AlignedWord, Word
from xib.aligned_corpus.data_loader import AlignedTextBatch
from xib.aligned_corpus.ipa_sequence import IpaSequence

from linear_b_adapter import GREEK, initialize, predict
from linear_b_benchmark import read_json, write_json


def audit(inputs, output):
    data = read_json(inputs)
    assert set(data["labels"]) == {"train", "dev"}
    train = sorted(data["labels"]["train"])
    vocab = data["vocabulary"]
    dev = data["labels"]["dev"]

    with tempfile.TemporaryDirectory() as work:
        sandbox = Path(work)
        blind = sandbox / "blind"
        blind.mkdir()
        write_json(blind / "train.json", train)
        write_json(blind / "candidate_vocabulary.json", vocab)
        args = SimpleNamespace(blind=blind, out=sandbox / "adapter", threads=1)
        manager, identity = initialize(args)

        native_charset = AlignedTextBatch.lost_char_set
        known = set("".join(train))
        assert identity["source_ids"] == ["<DELETE>", *sorted(known)]
        assert len(set(identity["source_ids"])) == len(identity["source_ids"])
        for index, unit in enumerate(identity["source_ids"]):
            assert native_charset.to_id(unit) == index and native_charset.to_unit(index) == unit

        train_rows = (args.out / "train.tsv").read_text(encoding="utf-8").splitlines()[1:]
        assert len(train_rows) == len(train)
        for expected, row in zip(train, train_rows):
            fields = row.split("\t")
            word = Word.from_saved_string(fields[2])
            assert word.form == expected and fields[2] == fields[3]
            assert fields[4:] == ["", ""] and str(word.main_ipa) == "a" * len(expected)

        unseen = {word for word in dev if set(word) - known}
        wrong_length = {word for word in dev if not g.min_word_length <= len(word) <= g.max_word_length}
        eligible = set(dev) - unseen - wrong_length
        for word in sorted(eligible):
            token = Word("lb", word, frozenset([IpaSequence("lb", "a" * len(word))]))
            sentence = AlignedSentence([AlignedWord(token, token, set(), set())])
            batch = AlignedTextBatch(get_array([sentence]), torch.LongTensor([len(word)]))
            ids = batch.unit_id_seqs.rename(None).tolist()[0]
            assert len(ids) == len(word) and all(index != 0 for index in ids)
            assert "".join(map(native_charset.to_unit, ids)) == word
        with patch.object(manager.model, "forward", side_effect=AssertionError("Unsupported input reached model")):
            blocked = sorted(unseen | wrong_length | {"", train[0][0]})
            assert predict(manager, identity, blocked) == {word: [] for word in blocked}

        raw_groups = defaultdict(set)
        segmentations = defaultdict(set)
        raw_to_ids = defaultdict(set)
        native_by_greek = {}
        for greek in vocab:
            raw = "".join(map(GREEK.__getitem__, greek))
            seq = IpaSequence("grc", raw)
            units = tuple(map(str, seq.units))
            _ = seq.feature_matrix
            key = str(seq)
            raw_groups[raw].add(greek)
            segmentations[key].add(units)
            raw_to_ids[key].add(raw)
            native_by_greek[greek] = key
        groups = identity["ipa_groups"]
        flattened = [form for forms in groups.values() for form in forms]
        assert len(flattened) == len(set(flattened))
        assert set(flattened).isdisjoint(identity["excluded_reference_forms"])
        assert set(flattened).union(identity["excluded_reference_forms"]) == set(vocab)
        assert all(native_by_greek[y] == key for key, forms in groups.items() for y in forms)
        for v in manager.model.vocab.vocab:
            assert tuple(map(str, v.units)) in segmentations[str(v)]

        homophones = {key: forms for key, forms in groups.items() if len(forms) > 1}
        substitutions = Counter()
        for forms in homophones.values():
            for a, b in combinations(forms, 2):
                if len(a) == len(b):
                    substitutions.update("→".join(sorted((x, y))) for x, y in zip(a, b) if x != y)
        ambiguous = {word for word, labels in dev.items() if any(
            set(groups.get(native_by_greek[y], ())) - set(labels) for y in labels
        )}

        features = Counter()
        sample_units = {}
        for c in ("ε", "η", "ο", "ω", "θ", "φ", "χ", "ξ", "ψ", "ζ", "f", "h", "y"):
            seq = IpaSequence("grc", GREEK[c])
            sample_units[c] = list(map(str, seq.units))
            features[c] = sum(c in y for y in vocab)

        model = manager.model
        model.eval()
        with torch.no_grad():
            embeddings = model.get_known_unit_emb(model.vocab).rename(None)
        embedding_groups = defaultdict(list)
        for unit, vector in zip(identity["known_unit_ids"], embeddings):
            embedding_groups[tuple(vector.tolist())].append(unit)
        unit_collision_groups = sorted(
            sorted(units) for units in embedding_groups.values() if len(units) > 1
        )
        effective_units = {
            unit: min(units) for units in embedding_groups.values() for unit in units
        }
        feature_groups = defaultdict(list)
        for ref in model.vocab.vocab:
            key = tuple(effective_units[str(u)] for u in ref.units)
            feature_groups[key].extend(groups[str(ref)])
        feature_sequence_group_by_form = {
            form: set(group) for group in feature_groups.values() for form in group
        }
        feature_ambiguous = sum(
            any(feature_sequence_group_by_form.get(y, set()) - set(labels) for y in labels)
            for labels in dev.values()
        )
        rows, columns = len(identity["known_unit_ids"]), len(identity["source_ids"])
        assert tuple(manager.model.unit_aligner.weight.shape) == (columns, rows)
        result = {
            "train_words_roundtripped": len(train),
            "dev_words_roundtripped": len(eligible),
            "source_sign_count": len(known),
            "source_id_count_including_delete": columns,
            "unknown_dev_signs": sorted(set("".join(dev)) - known),
            "unknown_dev_words": len(unseen),
            "ineligible_dev_length_words": len(wrong_length),
            "unsupported_inputs_rejected_without_forward": len(blocked),
            "greek_forms": len(vocab),
            "raw_ipa_groups": len(raw_groups),
            "greek_native_reference_ids": len(groups),
            "known_ipa_unit_ids_including_delete": rows,
            "raw_forms_by_marker": dict(features),
            "sample_segmentations": sample_units,
            "excluded_reference_forms_count": len(identity["excluded_reference_forms"]),
            "homophone_groups": len(homophones),
            "homophone_group_size_histogram": dict(Counter(map(len, groups.values()))),
            "homophone_forms": sum(map(len, homophones.values())),
            "homophone_pair_graphic_differences": dict(substitutions),
            "additional_collisions_from_native_normalization": sum(len(strings) > 1 for strings in raw_to_ids.values()),
            "same_serialization_distinct_native_segmentations": sum(len(units) > 1 for units in segmentations.values()),
            "dev_words_with_non_gold_homophone": len(ambiguous),
            "effective_unit_embedding_collision_groups": unit_collision_groups,
            "distinct_reference_sequences_under_embedding_equivalence": len(feature_groups),
            "dev_words_with_non_gold_embedding_equivalent_form": feature_ambiguous,
            "feature_group_size_histogram": dict(Counter(map(len, feature_groups.values()))),
            "square_regularizer_ideal_raw_lower_bound": (rows - columns) ** 2 / columns,
        }
        write_json(output, result)
        print("TEST05_RESULT " + json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.inputs, args.output)
