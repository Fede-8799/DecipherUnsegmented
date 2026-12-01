# Linear B — TACL 2021 transfer experiment

## Scope
Use the exact 2019 NeuroDecipher full lexical benchmark:
https://github.com/j-luo93/NeuroDecipher/blob/480bad2487820e3737fecfdd108214efa769e34b/data/linear_b-greek.cog
SHA256 0e8099cd9f02c36fc14599d9bc12836489816c0b1d17f471e723b98c978b10fa.
919 source forms, 1418 candidate Greek forms, 70 signs. Do not silently correct
or filter the corpus. This is a transfer experiment, not replication of the
2019 scores: the architectures and objectives differ. It is not a continuous
tablet corpus.

## Pre-registered split and independent scoring
- 735 train, 92 development, 92 final test source forms; seed 20261201.
- Connected components sharing exact Greek targets are kept together.
- Original glyphs only, with no syllabic key or source-to-Greek mappings in
  the training process. Separate gold files from blind model inputs.
- Candidate Greek vocabulary is the same unpaired closed set for all splits;
  it is derived from the benchmark, so this is not an open-vocabulary test.
- Dev at step 1000/2000/3000; final test only after model selection is frozen.
- Report A@1/5/10, MRR@10, coverage, exact counts, uniform baseline; abstentions
  count as misses. Report unseen signs and any unscorable entries.
- Do not tune using final gold or silently discard difficult examples.

## Training plan
Use the same pinned TACL 2021 environment and native objective as the Gothic
pilot. Proposed first run 3000 steps, 4 CPU threads, microbatches 100 x 4 if
validated, logs every step, persistent checkpoint every 25, diagnostics every
100, sequential 100-step chunks. Separate checkpoint namespace and concurrency
group. No training until a Linear B smoke test and numerical resume gate pass.
The 30000-step experiment is optional, pre-register its schedule and do not
assume that extending a completed 3000-step annealing schedule is equivalent.
Do not automatically start it. Preserve all run results, not just best seeds.

## Required adapter before training
The TACL implementation has no native Linear B configuration. Treat unknown
source glyphs as atomic text units, not as decoded phonetic syllables.
Use a documented Greek-side phonetic representation, audit homophones and
length limits, and keep an exact mapping from every output candidate to its
original Greek string(s). Check whether the text-mode feature pipeline requires
a source-only placeholder; never supply gold phonetics. Freeze training source
unit IDs and the reference vocabulary IDs in every checkpoint; held-out input
must use those same IDs, and unseen signs must be reported as unsupported rather
than remapped. Do not concatenate unrelated words into fictitious tablets.
Use native span selection, no oracle boundaries. Report the limitations of
isolated word forms and validate output ranking on a small synthetic control.
Independent evaluation uses frozen weights and annealed inference state; no
optimizer steps, no checkpoint writes, no target mapping visible at inference.
Save ranked candidates before the scorer accesses gold. Ensure trainer never
opens the gold files. Add positive/negative tests for these guarantees.

## Interpretation
Compare both engines on the same frozen data and scoring rules (including a
transductive comparison to the old full-corpus run if necessary). A failure
in both is evidence for investigating the shared corpus, not proof that the
corpus is defective: model mismatch, representation, optimization, vocabulary
and objective remain alternative explanations. A robust corpus diagnosis needs
a second independent source or a controlled synthetic corruption experiment.

## Current status
The lexical split and independent scorer are implemented in
linear_b_benchmark.py. The preflight tests only preparation/scoring, not
the neural adapter or training. No modification to the Gothic branch.
