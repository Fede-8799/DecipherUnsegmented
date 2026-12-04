"""Prepare authorized dev labels from the pinned original without decoding other answers."""
import hashlib
import json
import sys
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/j-luo93/NeuroDecipher/480bad2487820e3737fecfdd108214efa769e34b/data/linear_b-greek.cog"
BLIND = {"train": "8c73a693831218770805fec2ecd4c07a4d557588d6291b611afa31ca00778164",
         "dev": "06582f418b9e7ec16b2e95c8fe0f61f419cff5b4e21ba710e71d0514e75b3300",
         "candidate_vocabulary": "a0563114a217bb06480697d2d62777b0c397a48ec2a6a25e74fc50a42585603b"}
DEV_LABELS = "23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4"


def prepare(root):
    with zipfile.ZipFile(root / "artifacts/15595100644.zip") as z:
        for key, digest in BLIND.items():
            buf = z.read(key + ".json")
            assert hashlib.sha256(buf).hexdigest() == digest
            (root / (key + ".json")).write_bytes(buf)
    allow = set(json.loads((root / "dev.json").read_text()))
    digest = hashlib.sha256()
    result = {}
    with urllib.request.urlopen(SOURCE, timeout=60) as stream:
        for line in stream:
            digest.update(line)
            prefix, tab, opaque = line.partition(b"\t")
            word = prefix.decode().strip()
            if word not in allow:
                continue
            assert tab and word not in result
            result[word] = sorted({unicodedata.normalize("NFC", s.strip())
                                   for s in opaque.decode().split("|")} - {"", "_"})
    assert digest.hexdigest() == "0e8099cd9f02c36fc14599d9bc12836489816c0b1d17f471e723b98c978b10fa"
    assert set(result) == allow
    buf = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    assert hashlib.sha256(buf).hexdigest() == DEV_LABELS
    (root / "dev-labels.json").write_bytes(buf)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
