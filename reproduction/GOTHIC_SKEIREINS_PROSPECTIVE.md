# Skeireins prospective blind transfer
This branch contains no Skeireins labels, scoring, fitted thresholds or raw text redistribution.
The legacy 633-candidate vocabulary is filtered by Biblical development gold, not by Skeireins.
This is restricted-vocabulary transfer, not a like-for-like comparison with MIT.

## Frozen inputs and exclusions
Use the Wulfila archive matching the Biblical provenance. Original model and vocabulary are unchanged.
No primary biblical training verse/annotation was consulted while defining the source eligibility mask
except for surface-only duplicate and contiguous five-token exclusion. Wulfila TEI B19 quote tags are
excluded by whole source segment. Scholarly quote locator crosswalk covers all 37 appendixed items from
Falluomini (sections A, Bi, Bii), using Bennett/Snædal line boundaries transcribed by Petersen
as an independent crosswalk, never as the model corpus. Both normalized char streams were aligned
monotonically leaf-by-leaf. Projection covers the intervening editorial insertions between neighboring
aligned characters; intersecting Wulfila segments are fully excluded. 30 quotations have >=95% character
coverage in both projections and a verified 25-line column count; use full columns for the other seven.
The frozen source crosswalk records both half-open offsets and the strict 22 source reserve IDs. It
contains metadata only. Source text reference: https://wulfila.be/gothic/download/
Crosswalk display: https://www.gotica.de/skeireins/text.html and source method:
https://www.gotica.de/skeireins/intro.html . Falluomini appendix:
https://pure-oai.bham.ac.uk/ws/files/27972042/Commentaries_Catenae_and_Biblical_Tradition.pdf#page=311

The pinned source is reassembled with the historical orthographic transcriber and 4–100 character
chunk policy. Reject exact original text/IPA training chunks, contiguous five-token IPA overlaps
in actual Biblical chunks, and unsupported alphabet. Pass only one pseudo-token/chunk with blank
annotation columns. The minimum blind gate is 12 chunks and 5 leaves, not a significance claim.

## Safe frozen restoration and inference
Verify Git blob and complete SHA256, statically isolate and hash the known model-only byte range
with no external pickle memo dependencies, copy only referenced binary storage, and use
PyTorch's restricted weights-only loader without adding allowlisted globals. Leave optimizer,
RNG, inventory and reconstructed text out of prediction artifacts. Old runtime reads only numeric
NPZ with allow_pickle=False; same scientific configuration and Biblical Top1/5/10 2317/2863/2896
on 7066 must pass in a separate control process before blind inference. A fixes the native start
and end; G competes lengths at the same starts. Emit equal numbers of candidates, no Skeireins
ranking metrics. Treat rankings and manifests as blind evidence. Do not inspect labels or choose
a decoder based on these rankings.

## Deferred grading
Freeze confirmatory decoder using only Biblical studies. Later a separate scorer should use exact
stem span + attested PG stem as primary, legacy prefix secondary; report ambiguity/rejection and
OOV/representability on all eligible links. Wulfila lemma analysis is automatic in places; ambiguous
or unattested links need blind independent adjudication, not guessed targets. No grading in this job.
