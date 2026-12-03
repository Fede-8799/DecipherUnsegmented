# Frozen Skeireins confirmatory A vs B
This is an **unscored** restricted-vocabulary external transfer on the unchanged 44 chunks from
seven manuscript leaves. The 633 candidates are selected by Biblical-development gold, not by the
Skeireins. The weights are unchanged 400×1 at 2600. A is the native decoder; B is the only frozen
confirmatory candidate, chosen using Biblical development. G remains separately archived, not primary.
No Skeireins lexical labels, uncertainty labels, starts or ends are available to predictions.

B keeps the original fixed interval score and the number of native intervals, with a centered
additive-smoothed alpha=0.5 orthographic trigram on skipped positions. Use exactly the original
DP, native uniform-path optimality tolerance, gain threshold and identical emitted list budgets
at Top1, Top5, Top10 per chunk. First reproduce the cross-book development control at exact
reference counts; the external test fit differs intentionally: **all Biblical primary chunks**,
including Biblical repetitions, but zero Skeireins observations in its fitting or centering.
The provider input reserve was already checked for exact model text/IPA training overlap and
contiguous five-token overlaps; fail closed on any manifest, exact orthographic/IPA input,
candidate order, authenticated archive, or archived A list mismatch. The prior unscored A/G job
is never modified. Record any change in segmentation as unscored evidence, never as accuracy.

## Protocol for a separately authorized, blinded annotation phase
1. Lock the source archive and crosswalk, normalized original Wulfila spans, surviving chunk IDs,
   immutable A/B prediction artifact digest, exact-primary metric and eligibility rules before
   appointing annotators. Annotators get source text with the pinned TEI reading and relevant
   lemma entries and a frozen external PG attestation bibliography, but neither predictions
   nor arm identities, rankings, or results.
2. Two independent annotators map reliable source stems to exact start/end model-text character
   offsets and record the Gothic lemma, morphology, independently attested Proto-Germanic
   target stem(s) and citations/entry identifiers. A third reviewer resolves disagreements without
   viewing predictions. A repaired reading is permitted only if it matches the pinned modeled
   text without inserting or moving characters. Multiple semantically plausible etymologies, uncertain
   or ambiguous source readings, uncertain stem boundaries, no attested target, and text/offset
   mismatches are separate rejection categories. Never guess a reconstruction merely to score it.
   Only genuinely supported parallel target variants may enter the allowed target set.
3. Once the locked gold is complete, give a separate scorer the mapping of supported canonical
   target IPA to the existing vocabulary. Do not fold unattested or unresolved items into model misses.
   Count supported but absent-from-vocabulary items separately and as misses in the primary all-valid
   denominator; also provide a secondary representable-only denominator. Freeze representability
   before matching predictions and distinguish coverage, annotation missingness and OOV.
4. Primary strict: exact source start and end and attested PG stem. Report paired A/B Top1/5/10,
   counts/denominators, paired gains and losses, per-leaf results and uncertainty clustered by
   manuscript leaf; report the historical prefix rule separately. Seven leaves make nominal
   intervals unstable. If eligible scored material is inadequate, report it as exploratory or decline
   to claim confirmation. Do not tune, substitute G, revise filters or choose the more favorable
   metrics after opening scores. Compare neither to 82% MIT nor to scored Biblical training as if
   they were the same protocol.
