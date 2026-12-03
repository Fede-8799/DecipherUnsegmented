# Frozen Gothic scoring audit

Run: 47082880521

No training. Paper 82.0% is not a matched-input reference.

| Step | Test | Oracle | A@1 | A@5 | A@10 |
|---|---|---|---:|---:|---:|
|2600|No completed summary|—|—|—|—|
|3000|No completed summary|—|—|—|—|

## Interpretation
Paired transitions, A miss partition, overlap with exact-boundary oracle failure, and B/C recovery overlap are in each summary.json. Do not add marginal improvements. Gold tests are separately marked. A failed gate blocks interpretation.

The local proposal C/F is not a nonoverlapping global decoder; proposal counts are in anomalies. Next: inspect gate failures first; then quantify paired changes and review ties, proposal volume and oracle limitations before further changes.
