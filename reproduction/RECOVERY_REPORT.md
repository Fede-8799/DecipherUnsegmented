# TACL 2021 reproduction — initial recovery report (2026-11-30)

## Verified source
- Imported DecipherUnsegmented main matches authors' exact commit 3cdd0f42572a6af5f4c386a09f322d8fbf3b8347. Its README explicitly lists unfinished cleanup tasks, and du/main.py is a stub.
- Authors' xib/tacl commit 50dd1d4133ad154d89f37c476ad7a4adff06e970 contains ExtractModelV2, ExtractTrainer, AlignedExtractEvaluator and FinalPgm, FinalNon, FinalAng, FinalUga, FinalXib configurations. Its dev_misc gitlink is 8cb3c73bebe444dd22da25e44a3fe05d13aff8c5. The preflight fetches these commits directly, without modifying original source. xib/setup.py references two Cython files absent in this tree; PYTHONPATH is used instead of attempting an invalid legacy build.
- Paper: https://aclanthology.org/2021.tacl-1.5/ (Table 1, Table 2, Appendices A.2 and A.3).

## Data gate — BLOCKED
FinalPgm references:
- data/wulfila/processed/corpus.got-germ.trunc.tsv
- data/wulfila/processed/germ.matched.trunc.stems

Neither exists in the checked upstream trees. AlignedCorpus.from_tsv expects sentence_idx, word_idx, lost_token, lost_lemma, known_tokens, known_lemmas, and when stemming is enabled, lost_stems and known_stems. The aligned gold fields are required by the original evaluator.
The independent collection Nacryos/ancient-scripts-datasets at e1c4602ab6943532a778d427b3266c45d3a5941c contains Wulfila raw text and TEI archive, but not the matched Gothic/Proto-Germanic corpus or the 613-entry stem vocabulary. Its Ugaritic .cog files are from the predecessor and must not be silently relabelled as TACL aligned data.
Original paper describes 40,518 Gothic tokens, 7,883 Gothic matches and 613 PG stems (also ON 529, OE 627); stemming uses Gomorphv2 and grammatical descriptions, IPA conversion uses CLTK and rules based on Ringe, etymological matches derive from Wiktionary descendant trees. These published counts are validation targets, not proof of data identity. Reconstructing data from a different snapshot is an independent replication, not an exact reproduction.
Source: https://github.com/Nacryos/ancient-scripts-datasets/tree/e1c4602ab6943532a778d427b3266c45d3a5941c/data/gothic
Primary source: https://wulfila.be/gothic/download/

## Planned first 10% pilot
- Use verified aligned TSV and vocabulary; preserve vocabulary in full. Script prepare_gothic_10pct.py requires input hashes and provenance, and samples 10% of whole sentence groups, fixed seed 20261130. It preserves rows, not exact 10% of tokens; reports realised token-row fraction. Heldout 90% is separate; an audited evaluator adapter is needed because upstream manager registers the same data_path for training and dev. No gold information should be used to select seeds or candidate models.
- Start from FinalPgm, unsegmented (WR 0%). Original paper Table 2 reports A@10=0.863 for full model at WR=0%, not a 10% corpus result. Appendix A.3 reports 3000 steps, SGD lr 0.2, dropout 0.5, 100 feature dimension, temperature 0.2, five random runs per setting/schedule with best reported. Check code defaults vs paper explicitly. Do not equate 10% pilot to published benchmark.
- Preflight uses a candidate legacy CPU environment (Python 3.8, PyTorch 1.13.1 CPU, CLTK 0.1.121, pandas 1.5.3, NumPy 1.23.5, ipapy 0.0.9); this is not an author-provided dependency lock. pip freeze and tests archived. No training until input and environment gates pass.
- Next: obtain exact aligned TSV and stem vocabulary plus preprocessing scripts/commit and original launch commands from authors, or explicitly reconstruct independent data with provenance. Preserve all results, including unsuccessful tests. 
