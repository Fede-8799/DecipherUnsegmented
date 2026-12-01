# Linear B v2 · Validation results

[Source commit](https://github.com/Fede-8799/DecipherUnsegmented/commit/9bd683aeae614878bd872ccd7d392a03d41e2ad9) · [Training workflow](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46717674050)

| Frozen band | Reachable / 92 | Whole-word Top 1 / 5 / 10 (hits) | Random Top 10 | MRR | Native coverage / 92 | Seconds | Peak RSS (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ±2 | 12 | 1 / 1 / 1 | 1.13% | 0.01363 | 7 | 114.4 | 817 |
| ±4 | 72 | 1 / 1 / 1 | 1.35% | 0.01504 | 7 | 115.3 | 817 |
| ±5 | 88 | 1 / 1 / 1 | 1.28% | 0.01522 | 7 | 115.7 | 811 |

| Weight | Step | Lexical MRR | Random MRR | Native MRR | Top 10 hits | Peak training RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 10 | 0.01492 | 0.00886 | 0.00000 | 1 | 2343 |
| 10 | 10 | 0.00976 | 0.00886 | 0.00001 | 2 | 2353 |
| 0 | 10 | 0.01017 | 0.00886 | 0.00001 | 2 | 2348 |

Selected weight **100**. All three arms used ten updates and one seed. The development set was also used for selection. The observed ordering is exploratory.

The DP fixtures passed for three bands. See the per-band JSON for error bounds, and resume.log for the comparison of weights, optimizer, RNG and sampler.

[Persistent training checkpoints and development scores](https://github.com/Fede-8799/DecipherUnsegmented/tree/reproduction/linear-b-v2-checkpoints-46717674050).
