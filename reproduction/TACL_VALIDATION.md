# TACL 2021 recovery and scientific validation

## Scope and status

The pinned CPU environment ran the native `FinalPgm` manager, trainer and evaluator through a complete synthetic SGD/evaluation cycle. The independent API probes and patch regressions passed. The study's original Gothic alignment files could not be located. The Gothic pilot uses a separately identified reconstruction. It follows the public configuration and does not establish numerical reproduction of the publication. [Dataset provenance](GOTHIC_DATA_PROVENANCE.md) · [Validation evidence](logs/validation.json)

The `DecipherUnsegmented` release has demos, pretrained weights and an unfinished `du/main.py`. The runnable training path lives in its companion `xib/tacl` history. The repair fetches the three pinned commits in separate trees, checks the dependency gitlink and applies two unified diffs to an isolated worktree. The release, untouched xib tree and dev_misc tree can each be inspected independently. The legacy xib build references absent Cython files. Imports use the pinned sources on `PYTHONPATH`. The unused legacy extension paths have no role in the demonstrated FinalPgm run.

| Source | Pinned commit |
| --- | --- |
| [DecipherUnsegmented release](https://github.com/j-luo93/DecipherUnsegmented/tree/3cdd0f42572a6af5f4c386a09f322d8fbf3b8347) | `3cdd0f42572a6af5f4c386a09f322d8fbf3b8347` |
| [xib, tacl](https://github.com/j-luo93/xib/tree/50dd1d4133ad154d89f37c476ad7a4adff06e970) | `50dd1d4133ad154d89f37c476ad7a4adff06e970` |
| [dev_misc](https://github.com/j-luo93/dev_misc/tree/8cb3c73bebe444dd22da25e44a3fe05d13aff8c5) | `8cb3c73bebe444dd22da25e44a3fe05d13aff8c5` |

## Compatibility and patch review

The lock targets Linux x86-64, CPython 3.8.20 and PyTorch 1.13.1+cpu. It pins transitive packages as well as NumPy 1.23.5, pandas 1.5.3, ipapy 0.0.9, CLTK 0.1.121, typeguard 2.13.3 and the build tools. It is a tested compatibility lock. The authors' exact environment was unavailable. Version pinning was verified by installation into a new venv and `pip check`. The first previous workflow failed for missing typeguard. After pinning it, the second workflow reached 12 passes and four focused legacy failures. The third reproduced those failures and found the two production errors independently. [First run](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46488264222) · [Second run](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46491396481) · [Third run](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46492700301)

| Patch | Evidence and effect |
| --- | --- |
| [001](patches/001-ipa-sequence-language.diff) | Integer indexing and slicing tried to pass an undefined `lang`. Pass the stored language and existing units to the constructor. No tokenisation or feature definition changes. |
| [002](patches/002-orthographic-annotations.diff) | Orthographic annotation put mutable sets inside a set. Collect surface forms for words and constituent forms for stems, whose API has no `form` attribute. IPA annotation still unions existing IPA sequences, with the same deduplication and length filters. The original alignment offsets and annotation membership rules are preserved. |

## Original tests and independent checks

The full original xib suite runs in both trees with collection continuing after the missing-module error. Pytest reports **13 passed, 24 failed and one collection error** in both trees. Four of the 13 pass entries are imported test helpers collected by pytest. The validator checks the identity and diagnostic of every expected failure and preserves the raw output and exit status. The original test files are byte-identical across the two trees.

| Original exception | Diagnosis |
| --- | --- |
| IPA sequence test | Calls the pre-language constructor. Current API probes check both parsing and language-preserving subsequences. |
| Two aligned corpus tests | Use the old constructor, scalar annotation offsets and single `is_ipa` keyword. The overlap-rejection assertion also predates a deliberate change in the branch. Current tests exercise the current split orthography/IPA API. |
| Predictor new-style test | Expects the discontinued `new_style` dispatch and suffixed feature keys. The branch's Predictor selects legacy category names. FinalPgm obtains its IPA embeddings through `DenseFeatEmbedding`. |
| 20 legacy `ipa/process_test.py` cases | Depend on the absent `use_atomic_ipa` configuration. FinalPgm uses `IpaSequence` with the aligned corpus loader. |
| Legacy data-loader collection | Imports the deleted `xib.data_loader`. FinalPgm uses `xib.aligned_corpus.data_loader`. |

The five supplied API checks pass after the patches. Three additional regression tests verify index and slice behaviour, annotation deduplication and multi-part stem annotation in both representations. The smoke checks character-probability normalisation, the insertion-cost offset, a scalar edit-DP reference, a scalar segmentation partition, the weighted training objective, gradient finiteness, changes to seven phonetic feature matrices and the unit aligner, and the evaluator's counts and PRF against emitted predictions. A repeat with permuted gold cognates produced identical training metrics and all 13 model tensors bit for bit. Both smoke runs save a step-one checkpoint. Synthetic scores test execution and accounting only. [Smoke evidence](logs/smoke-result.json)

## Mapping from paper to pinned implementation

The audit follows the `FinalPgm` call graph from CLI and registry to TSV/corpus, known vocabulary, batches, embeddings, span proposal, both dynamic programmes, the objective, SGD and the native evaluator. Historical preprocessing helpers and the unused legacy test paths were reviewed for provenance. Coverage of other configurations, the GPU and optional ablation paths remains unverified. [Paper, §§3–4, Appendix A](https://aclanthology.org/2021.tacl-1.5.pdf)

| Paper | Source path in xib | Agreement and scope |
| --- | --- | --- |
| §3.1 and Appendix A.2, alphabetic lost-side text and known-side IPA vocabulary | `aligned_corpus/{corpus,dataset,data_loader,vocabulary,ipa_sequence}.py` | The text batch concatenates surface forms within each group. The dataset parses lost-side IPA for its general data API, while the model receives lost-side grapheme IDs and known-side IPA embeddings. The global IPA vocabulary is read independently. The all-span proposer does not consume gold stems or token boundaries. The gold annotation path is exercised by the evaluator. |
| Eqs. 3–4 and Fig. 3, phonetic geometry and mapping | `model/modules.py::DenseFeatEmbedding` and `model/extract_model.py::get_known_unit_emb,get_lost_unit_emb,ExtractModelV2.get_log_probs` | Seven 100-dimensional feature embeddings, concatenation, weighted known-unit sum for lost graphemes, then dot product and row-wise softmax with temperature 0.2. The code applies dropout 0.5 and known-vector normalisation. Context convolution is present with weight zero in FinalPgm. |
| Eq. 2 and §3.2.2, monotonic alignment | `model/extract_model.py::_get_matches,_update_fs,_get_costs` | The code considers deletion, replacement and two-symbol emission with an insertion penalty and prunes intermediate positions outside a ±2 band. The default uses a softmin-weighted **average of costs** for transitions, where the paper describes a hard best alignment. The public default was kept. A known candidate has a uniform vocabulary prior. |
| Eq. 1 and Eqs. 11–14, segmentation marginal | `model/extract_model.py::_prepare_return,_run_ctc_v2` and `model/span_proposer.py::SpanBias` | The DP alternates single unmatched graphemes with candidate matched spans of length 4–10. Training sums over the legal tag paths in log space, with uniform unmatched emissions and fixed tag priors. The uniform denominator uses the model’s lost-unit inventory, which includes the deletion index. Evaluation backtracks maximum-scoring paths with `inference_mode=old`. |
| Eqs. 5–10, quality, coverage and preservation | `model/extract_model.py::_get_thresholded_reward,_run_ctc_v2`, `training/{analyzer,trainer}.py` | The trainer minimises minus the expected reward plus a coverage hinge and squared column-mass regularisation. It weights these terms by 10, 10 and 100 respectively and uses character normalisation in the batch. The actual `reward_mode=thresh` applies a threshold and training scale 20 to the length-normalised quality. Coverage counts spans that pass the threshold and its target anneals from 1.0 to 0.5. These are source-specific differences from the paper's displayed score and coverage. `main_loss_hyper=0` leaves the marginal as a diagnostic, while the posterior expectations depend on it. Appendix A.3 repeats the coverage coefficient label for 100. The code assigns 100 to the preservation term. |
| Algorithm 1 and Appendix A.3 | `training/{manager,trainer}.py`, `cfg.py::FinalPgm` | SGD 0.2 for both parameter groups, clipping at 1.0 in the public config, 2,000 annealing steps and 3,000 total steps. The source uses a positive insertion cost that increases from 0.0 to 3.5, equivalent for the insertion factor to exp(−cost). The pilot uses one original seed and this one published schedule. The paper reports the best of multiple repetitions/schedules. |
| §4.2 and Table 2, A@K | `training/evaluator.py::AlignedExtractEvaluator` | The public evaluator selects one vocabulary item per decoded span and returns exact-content precision, recall and F1. The `top_k_predictions` option has no consumer in the pinned source. The pilot separately records top-K vocabulary candidates on the decoded spans with a strict gold-prefix criterion ending within one eligible stem span and a denominator of eligible gold tokens. The upstream PRF criterion accepts a matching start within the full annotated token. This is an independent diagnostic. It does not establish equivalence to the authors' unpublished ranking/scoring procedure. |

Table 2 gives 0.863 for the **full** variant with known Gothic sound mappings and 0% whitespace. The pilot uses the `FinalPgm` base defaults with all oracle flags false, 0% whitespace and the reconstructed 10% sample. The source/paper distinctions above were documented and left untouched. In particular, neither changing the edit operator to hard min nor restoring full-variant sound correspondences is part of this recovery.

## Re-run locally

Use the branch checkout and CPython 3.8.20 on Linux x86-64. Pass new output directories. The script writes the installed environment and logs without changing the repository checkout.

```bash
base=$PWD
PYTHON38=python3.8 bash reproduction/install_tacl.sh "$base/tacl-work"
source "$base/tacl-work/activate-tacl.sh"
python reproduction/validate_tacl.py "$base/tacl-work" "$base/tacl-validation-output"
bash reproduction/prepare_independent_gothic.sh "$base/tacl-work" "$base/tacl-gothic"
cd "$base/tacl-work/xib"
python "$base/reproduction/run_gothic_pilot.py" \
  --sample "$base/tacl-gothic/sample" \
  --vocab "$base/tacl-gothic/independent/pgm.stems" \
  --out "$base/tacl-gothic-pilot"
```

The metric adapter regression checks strict span matching, the fixed gold denominator and vocabulary rank across top-K cut-offs. The pilot writes `pilot-status.json` after the first successful SGD step, at the original 250-step check interval and after each real evaluation. It uses the upstream checkpoint schedule. The upstream restore path loads model weights only. An interrupted run cannot be described as a bitwise continuation without also restoring the optimizer, RNGs, sampler and annealing/tracker states.

## Verified run evidence

- The [clean GitHub validation](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46498207156) completed successfully. Its artifact includes the original test outcomes, both synthetic checkpoints and the compatibility lock as installed on the runner.
- The first local training attempt produced 77 alignment snapshots and exited after SIGKILL, before the first full trained checkpoint or trained evaluation. The cause of the signal was not established. The [local pilot log](logs/gothic-local-pilot.log) and [progress record](logs/gothic-pilot-progress.json) preserve this result.
- The [GitHub Gothic pilot](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46498802338) passed the acceptance gate and reproduced the input and sample hashes. Training started from the pinned seed and its status and metrics are archived by the workflow. The local alignment snapshot alone lacks the state necessary to resume a run.
- An evaluation of the initial checkpoint on the real 10% sample completed. The original evaluator produced 181 predicted spans and counted 645 eligible gold tokens. There were zero exact-content matches, and the independent prefix A@1, A@5 and A@10 each had zero hits. These values are the untrained baseline at step zero. [Initial evaluation](logs/gothic-initial-baseline.json) · [Run log](logs/gothic-initial-baseline.log)

The initial baseline runner accepts `--sample`, `--vocab`, `--checkpoint` pointing to `saved.init`, and a new `--out`. Use the same pinned environment and working directory as for training.
