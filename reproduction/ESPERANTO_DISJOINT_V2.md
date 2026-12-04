# Esperanto lexical-disjoint v2
- Nine arms: Esperanto, French, Italian, Latin, German, Russian, Turkish, Finnish, Romance pool. Finnish replaces K'iche' because of candidate supply constraints; capacity is checked by preflight, not assumed.
- 5000 distinct phonetic candidate forms per arm; Romance allocation balanced across six languages. All nine must pass before training.
- 5000 final held-out target types and 1000 calibration types, disjoint from training and each other in orthography, broad IPA and a conservative inflection-stripping proxy. The proxy is not a certified morphological/root analysis.
- No target labels or evaluation words fed to the target training loader. Self-control candidate lexicon can contain evaluation words by design, from independent reference sentences.
- Same target partition hashes in all arms; raw scores, word identities, alignments and self-retrieval ranks only for calibration and held-out words. Training loss is diagnostic only.
- Same model objective as previous Esperanto campaign (alpha=0.35), batch 400x1, seed 83017, regularizer 100 through 2000 then 10, 3000 steps, stage size 500, checkpoint plus RNG and sampler state. Eval every 500 including 0.
- Score arrays preserve all 5000 candidates, invalid scores are NaN. Calibration and final holdout must be analyzed separately. Freeze metric choices using calibration only, evaluate on final holdout after.
- No etymological accuracy claim without external gold; no linguistic affinity claim from training loss or self retrieval. A full root-disjoint guarantee is not established; the explicit proxy is audited.
