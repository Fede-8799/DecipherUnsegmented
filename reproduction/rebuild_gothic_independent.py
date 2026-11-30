"""Build independent Gothic / Proto-Germanic inputs from the pinned raw snapshots."""
import argparse
import csv
import hashlib
import json
import logging
import re
import runpy
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from dev_misc.trainlib.logger import create_logger
from xib.aligned_corpus.ipa_sequence import IpaSequence, InvalidIpaTranscription
from xib.aligned_corpus.transcriber import RuleBasedTranscriber

WULFILA_SHA = "1f6498c8f4e31d984543d4e48e9a448f77f531c823cf98aa6618708428074f73"
WIKTIONARY_SHA = "2a3ff843821d681bab4d8752a816a2e4a43d1ef3c03b50670a66d11c4868d605"
GOMORPH_SHA = "e19d7ce52bdf883c8c4b2a67aa027b3a3f1d8ef735d7625e07fec3727bf6a1a6"
GOTHIC_MAP = dict(zip("𐌰𐌱𐌲𐌳𐌴𐌶𐌷𐌸𐌹𐌺𐌻𐌼𐌽𐌾𐌿𐍀𐌵𐍂𐍃𐍄𐍅𐍆𐍇𐍈𐍉", "abgdezhþiklmnjupqrstwfxƕo"))
GOTHIC_CHARS = re.compile(r"[abdefghijklmnopqrstuwxyzþƕ]+")
PG_CHARS = re.compile(r"[abcdefghijklmnoprstuwxyzþðŋəæ]+")
PG_IPA = str.maketrans({"a": "ɑ", "g": "ɡ", "f": "ɸ", "h": "x", "þ": "θ"})
COLUMNS = ("sentence_idx", "word_idx", "lost_token", "lost_lemma", "known_tokens",
           "known_lemmas", "lost_stems", "known_stems")


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def checked(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual}")


def normalize_gothic(form):
    form = "".join(GOTHIC_MAP.get(char, char) for char in (form or "").lower())
    return form.replace("ï", "i").replace("-", "").replace("·", "")


def strip_diacritics(form):
    return "".join(char for char in unicodedata.normalize("NFD", form)
                   if not unicodedata.combining(char))


def word(lang, form, ipa):
    return f"{lang};{form};{{{ipa}}}"


def stem(lang, full_form, form, offset, ipa):
    return f"{lang};{offset}~{offset + len(form) - 1}@{form}:{{{ipa}}};{full_form}"


@lru_cache(maxsize=None)
def check_ipa(lang, raw):
    try:
        sequence = IpaSequence(lang, raw)
        if len(sequence):
            _ = sequence.feature_matrix
            return str(sequence), len(sequence)
    except (ValueError, InvalidIpaTranscription, AttributeError, KeyError):
        pass
    return "", 0


def read_descendants(path, stem_pgm, counts):
    pairs = defaultdict(set)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["lang_code"] != "gem-pro":
                continue
            descendants = [item for item in entry.get("descendants", []) if item.get("lang_code") == "got"]
            if not descendants:
                continue
            head = entry["word"].lower().lstrip("*")
            if not head or not PG_CHARS.fullmatch(strip_diacritics(head)):
                counts["pgm_entries_rejected_orthography"] += 1
                continue
            root = stem_pgm(head).split("@", 1)[1].split(":", 1)[0]
            broad = lambda value: strip_diacritics(value).translate(PG_IPA)
            root_ipa, size = check_ipa("pgm", broad(root))
            if not 4 <= size <= 10:
                counts["pgm_entries_rejected_stem"] += 1
                continue
            head_ipa, _ = check_ipa("pgm", broad(head))
            if not head_ipa:
                counts["pgm_entries_rejected_ipa"] += 1
                continue
            for descendant in descendants:
                lemma = normalize_gothic(descendant.get("word", descendant.get("roman", "")))
                if GOTHIC_CHARS.fullmatch(lemma):
                    pairs[lemma].add((word("pgm", head, head_ipa),
                                     stem("pgm", head, root, 0, root_ipa), root_ipa))
    counts["wiktionary_gothic_descendant_lemmas"] = len(pairs)
    return pairs


def main(args):
    checked(args.wulfila, WULFILA_SHA)
    checked(args.wiktionary, WIKTIONARY_SHA)
    checked(args.gomorph, GOMORPH_SHA)
    create_logger(log_level="WARNING")
    morphology = dict(runpy.run_path(str(args.gomorph))["MorphClassRegistry"]().items())
    stem_pgm = runpy.run_path(str(args.xib / "scripts/stemmer_FH.py"))["get_germ_stem"]
    counts = Counter()
    pairs = read_descendants(args.wiktionary, stem_pgm, counts)
    transcriber = RuleBasedTranscriber("got")

    @lru_cache(maxsize=None)
    def gothic_ipa(form):
        raw, = transcriber._transcribe(form)
        # The published Gothic converter leaves ordinary Latin q unresolved.
        return check_ipa("got", raw.replace("q", "kʷ"))[0]

    with ZipFile(args.wulfila) as source:
        tokens = ET.fromstring(source.read("tokens.xml"))
        lemmas = {node.attrib["id"]: node for node in ET.fromstring(source.read("lemmas.xml"))}

    @lru_cache(maxsize=None)
    def lemma_info(lemma_ref):
        lemma = lemmas.get(lemma_ref)
        if lemma is None:
            return "", ()
        spelling = lemma.findtext("form") or ""
        lemma_form = normalize_gothic(spelling)
        inflection = lemma.find("inflection")
        cls = morphology.get(int(inflection.get("class")) if inflection is not None else None)
        if cls is None:
            return lemma_form, ()
        try:
            root = cls(spelling.lower()).Root
            roots = [root.value] if root.is_simple else [value for _, value in root.items()]
        except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, AttributeError, IndexError):
            counts["lemma_morphology_errors"] += 1
            return lemma_form, ()
        return lemma_form, tuple(sorted({normalize_gothic(value) for value in roots if isinstance(value, str)}))

    args.out.mkdir()
    vocab = set()
    vocab_ipa = set()
    with (args.out / "gothic-pgm.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        rows, chars, block = [], 0, 0

        def flush():
            nonlocal rows, chars, block
            if 4 <= chars <= 100:
                for index, row in enumerate(rows):
                    writer.writerow((block, index, *row))
                block += 1
                counts["token_rows"] += len(rows)
                counts["matched_token_rows"] += sum(bool(row[-1]) for row in rows)
                counts["characters"] += chars
            else:
                counts["tokens_in_short_chunks"] += len(rows)
            rows, chars = [], 0

        for segment in tokens.iter("segment"):
            if segment.get("type") != "biblical" or segment.get("var") is not None:
                continue
            counts["primary_biblical_verses"] += 1
            for token in segment.findall("token"):
                counts["primary_biblical_tokens"] += 1
                form = normalize_gothic(token.findtext("form"))
                ipa = gothic_ipa(form) if GOTHIC_CHARS.fullmatch(form) else ""
                if not ipa:
                    counts["excluded_untranscribable_tokens"] += 1
                    flush()  # Never join text across an omitted token.
                    continue
                if chars + len(form) > 100:
                    flush()

                refs = {node.get("ref") for node in token.findall("analysis/lemma") if node.get("ref")}
                lemma = lost_stems = ""
                known_tokens, known_stems = set(), set()
                if len(refs) == 1:
                    lemma_form, roots = lemma_info(next(iter(refs)))
                    lemma_ipa = gothic_ipa(lemma_form) if GOTHIC_CHARS.fullmatch(lemma_form) else ""
                    if lemma_ipa:
                        lemma = word("got", lemma_form, lemma_ipa)
                    if lemma_form in pairs:
                        counts["matches_by_lemma_before_stem_check"] += 1
                        # A gold stem is a visible surface prefix, never a guessed orthographic span.
                        eligible = [(root, gothic_ipa(root)) for root in roots
                                    if 4 <= len(root) <= 10 and form.startswith(root)]
                        lost_stems = "|".join(stem("got", form, root, 0, ripa)
                                              for root, ripa in eligible if ripa)
                        if lost_stems:
                            known_tokens = {item[0] for item in pairs[lemma_form]}
                            known_stems = {item[1] for item in pairs[lemma_form]}
                            vocab.update(known_stems)
                            vocab_ipa.update(item[2] for item in pairs[lemma_form])
                else:
                    counts["missing_or_ambiguous_lemma_tokens"] += 1
                known = "|".join(sorted(known_tokens))
                rows.append((word("got", form, ipa), lemma, known, known, lost_stems,
                             "|".join(sorted(known_stems))))
                chars += len(form)
            flush()
    counts["segments"] = block
    counts["vocabulary_serialized_entries"] = len(vocab)
    counts["vocabulary_unique_ipa_entries"] = len(vocab_ipa)
    if not counts["matched_token_rows"] or not vocab:
        raise ValueError("No usable Gothic / Proto-Germanic alignment")
    (args.out / "pgm.stems").write_text("".join(line + "\n" for line in sorted(vocab)), encoding="utf-8")
    manifest = dict(kind="independent_replication",
                    inputs={"wulfila_archive": WULFILA_SHA, "kaikki_proto_germanic": WIKTIONARY_SHA,
                            "historical_gomorph_file": GOMORPH_SHA},
                    outputs={name: sha256(args.out / name) for name in ("gothic-pgm.tsv", "pgm.stems")},
                    counts=dict(sorted(counts.items())))
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (args.out / "provenance.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("wulfila", "wiktionary", "gomorph", "xib", "out"):
        parser.add_argument(f"--{param}", required=True, type=Path)
    main(parser.parse_args())
