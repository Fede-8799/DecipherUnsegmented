"""TACL lexical transfer: blind glyphs, frozen IDs, independent prediction.
No gold reads; no optimizer updates in this adapter. Run in the pinned TACL env.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from linear_b_benchmark import read_json, write_json, sha

# Explicit experimental broad ancient-Greek representation; source glyphs are
# never transliterated. Length neutralization and homophones are reported.
GREEK = dict(zip("αβγδεζηθικλμνξοπρςστυφχψωfhy",
                 ["ɑ","b","ɡ","d","e","zd","e","tʰ","i","k","l","m","n",
                  "ks","o","p","r","s","s","t","u","pʰ","kʰ","ps","o","w","h","y"]))
SCHEDULE = ("bij_reg", "ent_reg", "global_baseline", "temperature",
            "pr_hyper", "context_weight", "er", "ins_del_cost")


def build_inputs(blind, out):
    """Only the blind train file and unpaired candidate vocabulary are read."""
    train = read_json(blind / "train.json")
    vocab = read_json(blind / "candidate_vocabulary.json")
    assert len(train) == 735 and len(vocab) == 1418
    assert len(set(train)) == len(train) and len(set(vocab)) == len(vocab)
    assert all(all(0x10000 <= ord(c) <= 0x1007f for c in x) for x in train)
    full_train = train
    if os.environ.get("LB_COMBINED") == "1":
        import random
        train = sorted(random.Random(20261201).sample(full_train, round(len(full_train)*0.10)))
    out.mkdir(parents=True, exist_ok=True)
    # Text mode uses glyph IDs, not IPA features of the source. The constant
    # placeholder satisfies AlignedDatasetItem's unused feature-matrix field.
    # No labels, target correspondences, or source phonetic values appear here.
    with (out / "train.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["sentence_idx","word_idx","lost_token","lost_lemma","known_tokens","known_lemmas"])
        for i, x in enumerate(train):
            token = "lb;" + x + ";{" + "a"*len(x) + "}"
            w.writerow([i,0,token,token,"",""])
    raw_ipa = {y: "".join(GREEK[c] for c in y) for y in vocab}
    (out / "greek.words").write_text("".join("grc;"+y+";{"+raw_ipa[y]+"}\n" for y in vocab), encoding="utf-8")
    return full_train, vocab, raw_ipa


def initialize(args):
    import torch
    from dev_misc.arglib import g, parse_args, show_args
    from dev_misc.devlib import initiate
    from dev_misc.devlib.named_tensor import patch_named_tensors, register_tensor_cls
    from dev_misc.trainlib import set_random_seeds
    from xib.cfg import reg
    from xib.model.log_tensor import LogTensor
    from xib.training.manager import ExtractManager
    from xib.aligned_corpus.char_set import CharSetFactory
    from xib.aligned_corpus.ipa_sequence import IpaSequence

    train, vocab, raw_ipa = build_inputs(args.blind, args.out)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv[1:] = ["--cfg","FinalPgm","--data_path",str(args.out/"train.tsv"),
                    "--vocab_path",str(args.out/"greek.words"),"--log_dir",str(args.out/"native"),
                    "--lost_lang","lb","--known_lang","grc","--input_format","text",
                    "--no_use_stem","--min_word_length","2","--min_segment_length","2",
                    "--max_word_length","20","--char_per_batch","100","--accum_gradients","4",
                    "--eval_interval","100","--check_interval","100","--no_save_alignment"]
    if "LB_BAND" in os.environ:
        sys.argv[1:] += ["--alignment_band", os.environ["LB_BAND"],
                         "--feat_groups", os.environ.get("LB_FEATURES", "pcv"),
                         "--bij_reg_hyper", os.environ.get("LB_BIJ", "100")]
    native_seed = os.environ.get("LB_NATIVE_SEED")
    combined = os.environ.get("LB_COMBINED") == "1"
    if native_seed is not None:
        if combined:
            raise ValueError("LB_NATIVE_SEED is for the native Linear B control")
        sys.argv[1:] += ["--random_seed", str(int(native_seed))]
    if combined:
        sys.argv[1:] += ["--optim_cls", "adam", "--learning_rate", "0.001", "--aligner_lr", "0.001", "--context_weight", "0.2", "--random_seed", os.environ["LB_RESTART_SEED"]]
    initiate(reg, logger=True, log_dir=True, log_level=True, gpus=True, random_seed=True, commit_id=True)
    patch_named_tensors()
    register_tensor_cls(LogTensor)
    parse_args()
    show_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    set_random_seeds(g.random_seed)
    assert g.input_format == "text" and not g.use_stem
    assert not (g.use_oracle or g.use_full_oracle or g.use_vc_oracle or g.segmented)
    assert g.span_candidates == "all" and g.use_new_model and g.num_steps == 3000
    assert g.min_word_length == 2 and g.max_word_length == 20
    # AlignedCorpus asks for a known-language text charset even with no
    # aligned target words. Seed it from unpaired vocabulary, not gold.
    CharSetFactory().get_char_set(vocab, "grc", False)
    if combined:
        CharSetFactory().get_char_set(train, "lb", False)
    groups = {}
    for y, p in raw_ipa.items():
        seq = IpaSequence("grc", p)
        _ = seq.feature_matrix
        groups.setdefault(str(seq), []).append(y)
    syllabic_mode = os.environ.get("LB_SYLLABIC_MODE", "")
    if syllabic_mode:
        from syllabic_alignment import install
        install(syllabic_mode, float(os.environ.get("LB_LAG_WEIGHT", "0.5")))
    if combined:
        from combined_transfer import install_shared_inventory
        install_shared_inventory(os.environ.get("LB_FLOW_PATH"))
    manager = ExtractManager()
    source_charset = manager.dl_reg[manager.trainer.tracker.tasks[0]].dataset.corpus.char_sets["lb"]
    actual_vocab = [str(v) for v in manager.model.vocab.vocab]
    assert set(actual_vocab) <= set(groups)
    seen = set("".join(train))
    assert set(str(u) for u in source_charset if str(u) != "<DELETE>") == seen
    identity = {"source_ids": [str(u) for u in source_charset],
                "reference_ids": actual_vocab, "known_unit_ids": [str(u) for u in manager.model.vocab.char_set],
                "train_sha256": sha(args.blind/"train.json"),
                "vocab_sha256": sha(args.blind/"candidate_vocabulary.json"),
                "ipa_groups": {p: sorted(groups[p]) for p in actual_vocab},
                "excluded_reference_forms": sorted(y for p in groups if p not in actual_vocab for y in groups[p]),
                "source_min_length": g.min_word_length,
                "source_placeholder": "constant a; native text mode"}
    if native_seed is not None:
        identity["native_seed"] = g.random_seed
    if os.environ.get("LB_V2") == "1":
        identity["v2"] = dict(band=g.alignment_band, features=g.feat_groups, bij=g.bij_reg_hyper)
        assert 0 <= g.alignment_band <= 20
    if syllabic_mode:
        identity["syllabic"] = dict(mode=syllabic_mode, lag=2, weight=float(os.environ.get("LB_LAG_WEIGHT", "0.5")))
    if combined:
        flow_path = os.environ.get("LB_FLOW_PATH")
        identity["combined"] = dict(seed=g.random_seed, sample_seed=20261201, sample_fraction=0.10, inventory=100, prototype_dim=250, optimizer="adam", lr=0.001, norm_ratio=0.2, flow_sha256=sha(Path(flow_path)) if flow_path else None)
    write_json(args.out/"adapter_identity.json", identity)
    return manager, identity


def predict(manager, identity, inputs, progress=False, full_ranks=None, score_rows=None, score_limit=20):
    import torch
    from dev_misc import g
    from xib.aligned_corpus.corpus import AlignedSentence, AlignedWord, Word
    from xib.aligned_corpus.data_loader import AlignedTextBatch
    from xib.aligned_corpus.ipa_sequence import IpaSequence
    from dev_misc.devlib import get_array
    model = manager.model
    model.eval()
    known = set(identity["source_ids"]) - {"<DELETE>"}
    ranks = {}
    before = {k:v.detach().clone() for k,v in model.state_dict().items()}
    with torch.no_grad():
        for i,x in enumerate(inputs,1):
            if len(x) < g.min_word_length or len(x) > g.max_word_length or set(x)-known:
                ranks[x] = []
                continue
            token = Word("lb",x,frozenset([IpaSequence("lb","a"*len(x))]))
            sentence = AlignedSentence([AlignedWord(token,token,set(),set())])
            batch = AlignedTextBatch(get_array([sentence]),torch.LongTensor([len(x)])).cuda()
            ret = model(batch)
            # Native decoder determines whether the full lexical item is
            # extracted. No oracle span is passed to the model.
            records = manager.evaluator._get_annotations_for_batch(ret,batch)
            selected = any(s.start == 0 and s.end == len(x)-1
                           for seg in records[0].pred.segments for s in seg.single_segments)
            if not selected and full_ranks is None:
                ranks[x] = []
            else:
                values = ret.extracted.matches.raw_ll[0,0,len(x)-g.min_word_length].rename(None)
                assert torch.isfinite(values).all(), "Nonfinite matching scores"
                order = torch.argsort(values, descending=True, stable=True).tolist()
                if score_rows is not None:
                    score_rows[x] = [(j, float(values[j])) for j in order if float(values[j]) > -9999][:score_limit]
                ranked = []
                for j in order:
                    if not torch.isfinite(values[j]) or float(values[j]) <= -9999:
                        continue
                    # Homophones are ties: deterministic lexical expansion.
                    ranked.extend(identity["ipa_groups"][identity["reference_ids"][j]])
                    if full_ranks is None and len(ranked) >= 10:
                        break
                if full_ranks is not None:
                    full_ranks[x] = ranked
                ranks[x] = ranked[:10] if selected else []
            if progress and i % 25 == 0:
                print(f"INFERENCE_PROGRESS {i}/{len(inputs)}",flush=True)
    for k,v in model.state_dict().items():
        assert torch.equal(v.rename(None), before[k].rename(None)), k
    return ranks


def main(args):
    import torch
    manager, identity = initialize(args)
    trainer = manager.trainer
    if args.checkpoint:
        if not args.expected_identity:
            raise ValueError("Frozen checkpoint identity is required")
        assert identity == read_json(args.expected_identity)
        original_sha = sha(args.checkpoint)
        state = torch.load(args.checkpoint,map_location="cpu")
        assert state["variant"] == "linear_b_tacl_v1"
        assert state["identity"] == identity
        assert state["phase"] == "post_step"
        assert set(state["schedule"]) == set(SCHEDULE)
        manager.model.load_state_dict(state["model"],strict=True)
        for k,v in state["schedule"].items():
            setattr(trainer,k,v)
    else:
        # Initial-state smoke only; do not report as trained accuracy.
        assert args.smoke and not args.split == "test"
        for k,v in dict(bij_reg=0.,ent_reg=0.,global_baseline=1e-8,
                        temperature=.2,pr_hyper=10.,context_weight=0.,
                        er=1.,ins_del_cost=0.).items():
            setattr(trainer,k,v)
    inputs = read_json(args.blind/(args.split+".json"))
    if args.smoke:
        inputs = inputs[:8]
    ranks = predict(manager,identity,inputs,progress=True)
    assert set(ranks) == set(inputs)
    if args.checkpoint:
        assert sha(args.checkpoint) == original_sha
    write_json(args.out/"predictions.json",ranks)
    print("BLIND_INFERENCE_PASS",len(ranks),"predictions; model weights unchanged",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blind",required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--out",required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--split",choices=("train","dev","test"),default="dev")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--expected-identity",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
