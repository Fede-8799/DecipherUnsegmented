# Gothic and Proto-Germanic data provenance

## Original 2021 inputs

The public release and accessible xib histories did not contain `data/wulfila/processed/corpus.got-germ.trunc.tsv` or `data/wulfila/processed/germ.matched.trunc.stems`. The prior recovery report and the three preflight runs reached the same data gate. The release's Iberian CSV, Gothic pretrained weights and raw Wulfila mirror do not supply these two files. The historical xib preprocessing source refers to intermediate alignments and stem tables outside git. The current recovery does not use any NeuroDecipher 2019 dataset. [Original paper](https://aclanthology.org/2021.tacl-1.5.pdf) · [Earlier recovery report](RECOVERY_REPORT.md)

## Independent reconstruction

| Input | Identification and use |
| --- | --- |
| [Wulfila Gothic Bible](https://wulfila.be/gothic/download/) | Official XML archive dated 3 September 2026. Token order, forms and lemma references derive from `tokens.xml` and `lemmas.xml`. Use biblical segments without the XML variation marker. |
| [Kaikki Proto-Germanic dictionary](https://kaikki.org/dictionary/Proto-Germanic/index.html) | English Wiktionary dump of 1 October 2026, structured by Wiktextract on 30 October. Use descendants explicitly tagged Gothic. Match by normalised Gothic lemma without guessing unresolved or ambiguous token analyses. Credit Wiktionary contributors and Tatu Ylonen. |
| [Historical xib GoMorph source](https://github.com/j-luo93/xib/blob/8c75fb524a216b9ac65ec42dde346c03e85e362d/xib/gomorph.py) | The authors' earlier morphology classes yield candidate root variants. Accept each only if it is a literal surface prefix of length 4–10 with valid IPA. This conservative policy excludes candidates the published preprocessing may have retained. |
| [Pinned xib data helpers](https://github.com/j-luo93/xib/tree/50dd1d4133ad154d89f37c476ad7a4adff06e970) | The pinned Gothic rule transcriber supplies lost-token IPA with an explicit `q → kʷ` fallback for unresolved q. The reconstructed Proto-Germanic stems reuse `get_germ_stem` from `scripts/stemmer_FH.py`. The independent broad IPA conversion removes orthographic diacritics and maps `a, g, f, h, þ` to `ɑ, ɡ, ɸ, x, θ`. The exact Ringe converter used to make the original TSV and stem list was unavailable. The pinned IPA parser uses its default of omitting length marks. |

When a token's orthography or IPA cannot be loaded, split the block at that point so previously nonadjacent text cannot become contiguous. Long biblical segments are split at token boundaries into chunks of at most 100 characters, then internal word boundaries are hidden in the model batch. Chunks shorter than four characters are omitted. The legacy input format requires gold TSV columns; these are used for assessment. The complete known-side vocabulary is assembled from matched stems in the whole reconstruction before sampling, as intended for this pilot. `Vocabulary` deduplicates its IPA representations.

| Measure | Paper | Reconstructed |
| --- | ---: | ---: |
| Gothic token rows | 40,518 | 47,729 |
| Matched Gothic token rows before pilot sampling | 7,883 | 7,066 |
| Proto-Germanic reference vocabulary | 613 | 633 unique IPA entries, 682 serialized forms |
| Model segments before sampling | — | 3,879 |
| Selected pilot segments | — | 388 (10.003%) |
| Selected pilot token rows | — | 4,699 (9.845%) |

The sampler uses seed `20261130` and selects whole reconstructed segments. FinalPgm uses source seed `74823`, one 3,000-step round and both train and evaluation on the selected 10%, following its original transductive manager. The unused 90% manifest hash describes a disjoint partition for possible separate experiments. Both pilot loaders use the selected subset. A fresh download and rebuild reproduced the corpus, vocabulary and both sample hashes. The reference vocabulary remains whole.

[Input and reconstruction hashes](logs/gothic-reconstruction.json) · [Deterministic sample manifest](logs/gothic-sample.json)

The raw sources are fetched from their publishers and checked against the recorded SHA-256 values. If an endpoint changes, reconstruction stops at the hash check. Re-running this same reconstruction then requires the archived bytes that match the recorded snapshot. The pilot uses the independent data and published code configuration, so its metrics cannot validate the headline scores from the original corpus.
