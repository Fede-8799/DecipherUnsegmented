"""Verify a campaign checkpoint and choose the next bounded recovery step."""
import argparse
from pathlib import Path

import torch

from frozen_flow.protocol import TRAIN, VOCAB
from linear_b_benchmark import read_json, sha


def next_target(directory, variant, seed):
    checkpoint = directory / "checkpoint.pt"
    status = read_json(directory / "status.json")
    if sha(checkpoint) != status["checkpoint_sha256"]:
        raise ValueError("Checkpoint and atomic status file differ")
    saved = torch.load(checkpoint, map_location="cpu")
    identity, trainer = saved["identity"], saved["trainer"]
    expected = dict(rounds=5, epochs_per_round=10, final_demand=368, increment=74, warmup_rounds=2,
                    known_batch_size=0, source_chunk_size=8, learning_rate=.005, lag_mode=variant)
    if (saved["version"] != 1 or trainer["schedule"] != expected or status["schedule"] != expected
            or (identity["seed"], identity["threads"], identity["train_sha256"], identity["vocabulary_sha256"])
            != (seed, 4, TRAIN, VOCAB)):
        raise ValueError("Wrong replica, inputs, threads or training schedule")
    updates = status["updates"]
    if ((trainer["updates"], trainer["rounds_done"], trainer["epochs_done"])
            != (updates, status["rounds"], status["epochs"])
            or not 1 <= updates <= 50 or updates != 10 * status["rounds"] + status["epochs"]):
        raise ValueError("Unexpected optimizer position")
    final_ranks = directory / "ranks.json"
    if final_ranks.exists():
        ranks = read_json(final_ranks)
        if (ranks["checkpoint"] != status["checkpoint_sha256"] or ranks["step"] != 50
                or updates != 50 or status["rounds"] != 5):
            raise ValueError("Stale or premature ranking artifact")
        return updates, 0
    return updates, min(updates + 10, 50)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("variant", choices=("lag1", "lag2"))
    p.add_argument("seed", type=int)
    a = p.parse_args()
    print(*next_target(a.directory, a.variant, a.seed))
