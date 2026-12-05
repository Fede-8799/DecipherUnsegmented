# Gothic 400×1 record replications, 2026-12-05

Reference: 47362205731, job 145573889680, checkpoint 4100, Audit C 4308/7066 (60.97%); this is a transductive diagnostic, not an independent holdout or an equal candidate-budget comparison to the standard decoder.

Six independent launches from update 0. Historical 3000-update model horizon applies through step 3000, then the original 10000-step extension semantics, comparing all arms through 4200 and reporting the preselected matched 4100 step separately from the best observed checkpoint. Checkpoint cadence 100; jobs chained every 200. 400 characters/batch, accumulation 1, exactly 47729 occurrences and 3879 sequences, same verified frozen Wulfila snapshot and 633 IPA roots, same scorer (standard and Audit C separately). Original training objective, same boundary settings, no gold-boundary intervention. Checkpoint resumes exclusively within each new seed; historical checkpoint files are never consumed.

| Profile | Seeds | Model/aligner LR | Dropout | Bijection weight, updates 1–2000 → 2001–4200 |
|---|---|---|---|---|
| baseline | 83018, 83019, 83020, 83021 | .20/.20 | .50 | 100 → 10 |
| plus | 83022 | .22/.22 | .55 | 110 → 11 |
| minus | 83023 | .18/.18 | .45 | 90 → 9 |

The two modified arms are exploratory: seed and multiple settings change together. A single result does not attribute an effect to any one change. Maximum 2 active Gothic chains in this workflow because 8 other training runners were active at launch preparation. No existing workflow is cancelled or restarted.
