"""Reconstruct only the three unpaired input lists from published blind evidence."""
import argparse
from pathlib import Path

import torch

from linear_b_benchmark import read_json, sha, write_json
from frozen_flow.protocol import ANCHOR, DEV, TRAIN, VOCAB


def reconstruct(evidence, output):
    checkpoint = evidence / "checkpoint.pt"
    ranks = read_json(evidence / "ranks.json")
    if sha(checkpoint) != ANCHOR or ranks["checkpoint"] != ANCHOR or ranks["step"] != 50:
        raise ValueError("Wrong blind anchor checkpoint")
    identity = torch.load(checkpoint, map_location="cpu")["identity"]
    dev = sorted(ranks["full"])
    train = sorted(identity["source_words"])
    vocab = sorted(word for aliases in identity["greek_aliases"] for word in aliases)
    if set(train).intersection(dev) or sorted(ranks["native"]) != dev:
        raise ValueError("Invalid dev input partition")
    output.mkdir(parents=True, exist_ok=True)
    for name, words, digest in (("train", train, TRAIN), ("dev", dev, DEV),
                                ("candidate_vocabulary", vocab, VOCAB)):
        path = output / (name + ".json")
        write_json(path, words)
        if sha(path) != digest:
            raise ValueError("Unexpected blind list: " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct(args.evidence, args.output)
