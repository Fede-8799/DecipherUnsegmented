# Frozen Gothic scoring audit

Run: 47086813597

No training. Paper 82.0% is not a matched-input reference.

| Step | Test | Oracle | A@1 | A@5 | A@10 |
|---|---|---|---:|---:|---:|
|2600|A|False|32.79% (2317/7066)|40.52% (2863/7066)|40.98% (2896/7066)|
|2600|B|False|32.71% (2311/7066)|39.64% (2801/7066)|41.47% (2930/7066)|
|2600|C|False|36.50% (2579/7066)|48.50% (3427/7066)|56.30% (3978/7066)|
|2600|F|False|37.74% (2667/7066)|46.89% (3313/7066)|56.30% (3978/7066)|
|2600|D|True|55.69% (3935/7066)|74.47% (5262/7066)|78.56% (5551/7066)|
|2600|E|True|45.66% (3226/7066)|62.31% (4403/7066)|71.30% (5038/7066)|
|2600|Dnorm|True|53.92% (3810/7066)|73.48% (5192/7066)|77.91% (5505/7066)|
|2600|Enorm|True|47.96% (3389/7066)|60.88% (4302/7066)|71.67% (5064/7066)|
|3000|A|False|32.31% (2283/7066)|35.06% (2477/7066)|39.84% (2815/7066)|
|3000|B|False|32.04% (2264/7066)|34.32% (2425/7066)|40.11% (2834/7066)|
|3000|C|False|36.80% (2600/7066)|46.60% (3293/7066)|49.49% (3497/7066)|
|3000|F|False|37.67% (2662/7066)|45.98% (3249/7066)|53.23% (3761/7066)|
|3000|D|True|59.09% (4175/7066)|69.26% (4894/7066)|77.19% (5454/7066)|
|3000|E|True|48.06% (3396/7066)|61.29% (4331/7066)|65.04% (4596/7066)|
|3000|Dnorm|True|53.64% (3790/7066)|68.43% (4835/7066)|77.46% (5473/7066)|
|3000|Enorm|True|48.85% (3452/7066)|60.60% (4282/7066)|70.03% (4948/7066)|

## Interpretation
Paired transitions, A miss partition, overlap with exact-boundary oracle failure, and B/C recovery overlap are in each summary.json. Do not add marginal improvements. Gold tests are separately marked. A failed gate blocks interpretation.

The local proposal C/F is not a nonoverlapping global decoder; proposal counts are in anomalies. Next: inspect gate failures first; then quantify paired changes and review ties, proposal volume and oracle limitations before further changes.
