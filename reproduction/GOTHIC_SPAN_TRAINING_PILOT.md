# Paired Gothic span training pilot

The native training dynamic program already sums alternative globally compatible span paths. This pilot does not add gold spans or change the decoder. It tests whether reweighting viable paths by the strength of each span's ten best lexical candidates is better than the full-vocabulary marginal.

The variant interpolates 35% toward a top-10 log-mean likelihood, preserving the original vocabulary prior and masking. The control returns the exact original tensor. Evaluation never applies the intervention. Both arms start at the same 2,600 pre-eval checkpoint and run 200 updates with native 400 × 1 batching and unchanged optimizer/RNG state. The archived native A@1/5/10 at 2,800 is a replay gate. The two fixed evaluation protocols are the original decoder Top-K and the blind local span audit C. The gold data supplies only labels after candidate generation. All measurements are transductive, not held-out.

The runner logs synthetic gradient checks, a real gradient check in the variant, and machine-readable results at 2,600/2,700/2,800.
