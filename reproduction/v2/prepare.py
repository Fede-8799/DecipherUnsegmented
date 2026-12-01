import sys
from pathlib import Path
from benchmark_inputs import safe_inputs, canonical_hash
from linear_b_benchmark import write_json, read_json

source, dest = map(Path, sys.argv[1:])
labels, vocab = safe_inputs(source)
expected = read_json(Path(__file__).resolve().parents[1] / "diagnostics/test01_alignment_limits.json")
for name, words in labels.items():
    assert canonical_hash(words) == expected["input_hashes"][f"gold/{name}.json"]
assert canonical_hash(vocab) == expected["vocabulary_sha256"]
blind = dest / "blind"
blind.mkdir(parents=True)
for name, words in labels.items():
    write_json(blind / (name + ".json"), sorted(words))
write_json(blind / "candidate_vocabulary.json", vocab)
write_json(dest / "dev-labels.json", labels["dev"])
