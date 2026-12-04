"""Rebuild exactly one frozen Work view, passing only unpaired inputs to training."""
import shutil
import os
from pathlib import Path
import argparse, csv, hashlib, json
from dev_misc.trainlib.logger import create_logger
from corpus_common import Edition, input_files, write_text, basic_counts
from replica import lexical_layer, make_reference
from independent import matched

EXPECTED = {
    "mit-reconstruction": (37325, 2919, "1f9999f7943bb19472d7e4c0eb0a883fcafbbcaa4620d9c3d5d9bf33e36eec6b"),
    "proiel-biblical-control": (40515, 4746, "d9b44f80d6c574598dfdd573b9c7acbde9e0e0d32e39151671a4dd4f0680e21c"),
}
VOCAB = "8d379bfd96ba3a0d611e69e5631c942e5ee6840f429b07b6d1849d7b9828e4f0"
GOMORPH = "e19d7ce52bdf883c8c4b2a67aa027b3a3f1d8ef735d7625e07fec3727bf6a1a6"
LABEL_FIELDS = ("lost_lemma", "known_tokens", "known_lemmas", "lost_stems", "known_stems")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def gate(root, view):
    tsv, vocab = root/"engine.tsv", root/"pgm.stems"
    expected_count, expected_seqs, engine_sha = EXPECTED[view]
    reference = os.environ.get("GOTHIC_AUDIT_C_REFERENCE_VOCAB") == "1"
    expected_vocab = "cd4c004c6e48086d5696a52f4ddc68d47502978d8d023ff2408c689a6e83fc4d" if reference else VOCAB
    assert sha(tsv)==engine_sha and sha(vocab)==expected_vocab
    with tsv.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream,delimiter="\t"))
    assert len(rows)==expected_count and len({r["sentence_idx"] for r in rows})==expected_seqs
    assert all(not any(r[key] for key in LABEL_FIELDS) for r in rows)
    assert len(vocab.read_text(encoding="utf-8").splitlines())==(682 if reference else 598)
    wr0=root/"wr0.txt"
    assert len(wr0.read_text(encoding="utf-8").splitlines())==expected_seqs
    result=dict(view=view,words=expected_count,sequences=expected_seqs,engine_sha256=engine_sha,
                vocab_sha256=expected_vocab,training_label_rows=0,wr0_sha256=sha(wr0),training_fraction=1.0)
    print("FULL_UNPAIRED_INPUT_GATE_PASS",json.dumps(result,sort_keys=True),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("view",choices=tuple(EXPECTED))
    for k in ("snapshots","scratch","output","gomorph","xib"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    assert sha(a.gomorph)==GOMORPH
    create_logger(log_level="WARNING")
    edition=Edition(a.snapshots)
    replica,_=make_reference(edition,None)
    vocab,stats=lexical_layer(edition,replica,a.snapshots,a.gomorph,a.xib,None)
    assert (stats["positive_rows"],stats["serialized_lexicon_entries"],stats["unique_stem_ipa"])==(5414,598,557)
    if a.view=="mit-reconstruction":
        blocks=replica
    else:
        blocks,_=matched(edition,a.snapshots,a.scratch)
    expected_count,expected_seqs,_=EXPECTED[a.view]
    counts=basic_counts(blocks)
    assert (counts["token_rows"],counts["sequences"])==(expected_count,expected_seqs)
    input_files(a.scratch,blocks)
    a.output.mkdir(parents=True)
    for filename in ("engine.tsv","wr0.txt"):
        shutil.copyfile(a.scratch/"input"/filename,a.output/filename)
    write_text(a.output/"pgm.stems","".join(w+"\n" for w in vocab))
    gate(a.output,a.view)

if __name__=="__main__": main()
