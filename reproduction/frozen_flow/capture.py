"""Capture unrounded full-span lexical scores from the frozen campaign model."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from linear_b_adapter import SCHEDULE, initialize, predict
from linear_b_benchmark import read_json, sha, write_json
from mit2019_campaign import integrated_ranker


def native_ranker(checkpoint, blind, work, seed):
    os.environ.update(LB_NATIVE_SEED=str(seed), LB_V2="1", LB_BAND="20", LB_FEATURES="pcvd", LB_BIJ="100")
    manager, identity = initialize(SimpleNamespace(blind=blind, out=work, threads=4))
    saved = torch.load(checkpoint, map_location="cpu")
    if saved["identity"] != identity or saved["phase"] != "post_step" or saved["step"] != 50:
        raise ValueError("Native checkpoint identity, phase or update differs")
    manager.model.load_state_dict(saved["model"], strict=True)
    for key in SCHEDULE:
        setattr(manager.trainer, key, saved["schedule"][key])
    return manager, identity


def capture(evidence, blind, out, variant, seed):
    checkpoint = evidence / "checkpoint.pt"
    archived = read_json(evidence / "ranks.json")
    digest = sha(checkpoint)
    if archived["checkpoint"] != digest or archived["step"] != 50:
        raise ValueError("The archived ranks do not belong to a final checkpoint")
    work = out / "inference"
    if variant == "tacl":
        manager, identity = native_ranker(checkpoint, blind, work, seed)
    else:
        manager, identity, updates, rounds, mode, actual_seed = integrated_ranker(checkpoint, blind, work)
        if (updates, rounds, mode, actual_seed) != (50, 5, variant, seed):
            raise ValueError("Wrong integrated replica")
    words = read_json(blind / "dev.json")
    forms = [list(map(str, entry.units)) for entry in manager.model.vocab.vocab]
    aliases = [identity["ipa_groups"][key] for key in identity["reference_ids"]]
    raw_rows, full = {}, {word: [] for word in words}
    native = predict(manager, identity, words, full_ranks=full, score_rows=raw_rows, score_limit=None)
    scores = np.full((len(words), len(forms)), -np.inf, dtype=np.float64)
    for i, word in enumerate(words):
        for j, value in raw_rows.get(word, []):
            scores[i, j] = value
        if set(full[word]) != set(archived["full"][word]):
            raise ValueError("Replay changed the set of candidates for a dev word")
    if sha(checkpoint) != digest or set(words) != set(archived["full"]):
        raise ValueError("Checkpoint or dev identity changed during inference")
    replay = {
        "identical_full_lists": sum(full[w] == archived["full"][w] for w in words),
        "identical_top_10": sum(full[w][:10] == archived["full"][w][:10] for w in words),
        "identical_native_lists": sum(native[w] == archived["native"][w] for w in words),
    }
    np.save(out / "raw.npy", scores, allow_pickle=False)
    write_json(out / "axes.json", dict(words=words, forms=forms, aliases=aliases, replay=replay,
                                       checkpoint=digest, variant=variant, seed=seed, step=50,
                                       dev_sha256=sha(blind / "dev.json")))
    print("Blind replay:", replay, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "blind", "out"):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument("variant", choices=("lag1", "lag2", "tacl"))
    p.add_argument("seed", type=int)
    a = p.parse_args()
    capture(a.evidence, a.blind, a.out, a.variant, a.seed)
