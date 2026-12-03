# Equal-budget Gothic scoring audit

Run: 47090670487

No training. Paper 82.0% is not a matched-input reference.

| Step | Test | Oracle | A@1 | A@5 | A@10 |
|---|---|---|---:|---:|---:|
|2600|A|False|32.79% (2317/7066)|40.52% (2863/7066)|40.98% (2896/7066)|
|2600|G|False|31.05% (2194/7066)|39.58% (2797/7066)|45.43% (3210/7066)|
|2600|H|False|31.89% (2253/7066)|40.39% (2854/7066)|43.89% (3101/7066)|
|2600|I|False|29.99% (2119/7066)|38.44% (2716/7066)|40.60% (2869/7066)|
|2600|J|False|30.02% (2121/7066)|38.23% (2701/7066)|40.52% (2863/7066)|
|2600|D|True|55.69% (3935/7066)|74.47% (5262/7066)|78.56% (5551/7066)|

## Interpretation
Paired transitions, A miss partition, overlap with exact-boundary oracle failure, and G/H recovery overlap are in each summary.json. Do not add marginal improvements. Gold tests are separately marked. A failed gate blocks interpretation.

G keeps native starts and all lengths; H ranks local starts under the A quota; I uses greedy nonoverlapping top anchors; J uses one local reassignment per native start with nonoverlapping top anchors. Alternative pairs may still overlap. Compare emitted pair counts as well as starts. D is oracle only. No training.
