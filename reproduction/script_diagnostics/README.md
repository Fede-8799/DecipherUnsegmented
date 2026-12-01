# Deferred script diagnostics

This branch is intentionally dormant. No workflow, training hook or model configuration is changed by this module. It is not an alternative decipherment engine.

## Purpose

Begin with the logosyllabic working hypothesis. Diagnose reproducible anomalies before considering consonantal or exclusively semantic alternatives. Never infer a phonetic value from an iconographic label. A failed phonetic match may also reflect an unrelated reference language, spelling differences, sparse data, or a defective model.

## Interface

Run `python reproduction/script_diagnostics/diagnose.py --self-test` for the synthetic fixture.
Run `python reproduction/script_diagnostics/diagnose.py --corpus corpus.json --runs seed1.json seed2.json seed3.json --output diagnostics.json` only after the validated engine exports the required data.

Corpus JSON is a list of records such as:
```json
[{"id":"example-1","group":"artifact-1","split":"dev","signs":["X","Y"],"iconography":"category-A"}]
```
All values in the example are synthetic. Group duplicates, fragments and related impressions to avoid leakage across train/dev/test. Use neutral iconographic categories, not inferred meanings.

Each run JSON contains:
```json
{"reference":"known-control","model":"logosyllabic","protocol":"fixed-v1","seed":1,"occurrences":[{"id":"example-1","index":0,"reading":["k","a"],"consonant_fit":0.8,"vowel_fit":0.3,"heldout_score":0.6}]}
```
Reading is a list of explicitly tokenized hypothesized phonemes, or null. Fit values and heldout score must come from a predeclared, comparable external evaluation of the alignment or predictive model; null if unavailable. Do not call a score against a guessed reference a verified phonetic accuracy. Seeds must correspond to independent runs with the same reference and protocol. Missing predictions are not silently converted to successes.

## Diagnostics

- Reading distributions and within-occurrence agreement across seeds; dev/test separated.
- Position and adjacent-sign entropy, neutral iconographic counts on train/dev only.
- Paired consonant-vowel fit differences, aggregated by artifact group, with exact sign test and Holm correction across eligible dev comparisons.
- Artifact-level held-out scores, split separately.
- Exploratory flags, not translations or automated switches.

Initial thresholds (three seeds, ten independent groups, median gap 0.10, corrected p <= 0.05) are engineering defaults, not validated scientific thresholds. Calibrate on known control scripts first. Test output is descriptive and must not be used to select alternatives.

## Activation gate

1. Validate the phonetic component on known scripts, then the mixed logosyllabic model.
2. Implement and validate a neutral per-occurrence export from the selected engine; current word-ranking exports are insufficient.
3. Freeze reference languages, phoneme tokenization, scoring, splits and thresholds before evaluating the unknown corpus.
4. Inspect persistent anomalies on dev. Test a consonantal or semantic alternative only if motivated. Compare against the original model on untouched grouped holdout with equal evidence and complexity control; collect fresh holdout if reused.
5. A semantic flag only identifies a candidate for external verification; independent iconographic/contextual evidence is needed. No inference of translation or script type is warranted from a flag alone.

No real corpus or user-specific interpretation is stored here. No automatic execution is configured.
