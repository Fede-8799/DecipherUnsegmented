"""Read-only profiling reports and dev ranks for the blind Linear B campaign."""

import argparse
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import torch

from linear_b_adapter import predict
from linear_b_benchmark import read_json, sha, write_json
from mit2019.run import prepare_model


def select_threads(root):
    measurements, states = {}, {}
    for threads in (2, 4):
        path = root / f"threads-{threads}"
        status = read_json(path / "status.json")
        checkpoint = path / "checkpoint.pt"
        if status["updates"] != 1 or status["rounds"] != 1 or sha(checkpoint) != status["checkpoint_sha256"]:
            raise ValueError(f"Incomplete or changed {threads}-thread profile")
        phases = status["flow"]
        if len(phases) != 1 or phases[0]["demand"] != 74 or phases[0]["use_edit"]:
            raise ValueError("Profile did not finish the planned lexical E-step")
        seconds, peak_rss_kib = map(float, (path / "time.txt").read_text().split())
        measurements[threads] = dict(seconds=seconds, peak_rss_mib=peak_rss_kib / 1024, flow=phases[0])
        states[threads] = torch.load(checkpoint, map_location="cpu")["trainer"]["model"]
    max_delta = max((states[2][key] - value).abs().max().item() for key, value in states[4].items())
    eligible = [threads for threads, row in measurements.items() if row["peak_rss_mib"] < 12 * 1024]
    if not eligible:
        raise RuntimeError("Neither profile fits the campaign runner memory budget")
    threads = min(eligible, key=lambda t: measurements[t]["seconds"])
    result = dict(selected_threads=threads, max_absolute_weight_difference=max_delta, profiles=measurements)
    write_json(root / "selection.json", result)
    print((root / "selection.json").read_text(), flush=True)


def integrated_ranker(checkpoint, blind, work_dir):
    from xib.aligned_corpus.char_set import CharSetFactory
    from xib.aligned_corpus.data_loader import AlignedTextBatch
    from xib.training.evaluator import AlignedExtractEvaluator

    state = torch.load(checkpoint, map_location="cpu")
    expected = state["identity"]
    config = {key: expected[key] for key in ("seed", "band", "threads", "norm_ratio", "edit_penalty")}
    work_dir.mkdir(parents=True, exist_ok=True)
    model, _, _, actual = prepare_model(SimpleNamespace(blind=blind, out=work_dir, **config))
    trainer = state["trainer"]
    if state["version"] != 1 or actual != expected or trainer["epochs_done"] != 0:
        raise ValueError("Ranker requires a matching checkpoint at a completed round boundary")
    if trainer["rounds_done"] != trainer["schedule"]["rounds"]:
        raise ValueError("The campaign has unfinished rounds")
    model.load_state_dict(trainer["model"], strict=True)

    AlignedTextBatch.lost_char_set = CharSetFactory().get_char_set([], "lb", False)
    AlignedTextBatch.known_vocab = model.vocab
    manager = SimpleNamespace(model=model, evaluator=AlignedExtractEvaluator(model, None, model.vocab))
    keys = [str(form) for form in model.vocab.vocab]
    identity = dict(reference_ids=keys, source_ids=actual["source_charset"],
                    ipa_groups=dict(zip(keys, actual["greek_aliases"])))
    return manager, identity, trainer["updates"], trainer["rounds_done"], trainer["schedule"]["lag_mode"], actual["seed"]


def rank(args):
    checkpoint = args.checkpoint
    digest = sha(checkpoint)
    manager, identity, updates, rounds, _, _ = integrated_ranker(checkpoint, args.blind, args.ranks.parent / "inference")
    words = read_json(args.blind / "dev.json")
    full = dict.fromkeys(words, [])
    started = time.monotonic()
    native = predict(manager, identity, words, full_ranks=full)
    if sha(checkpoint) != digest:
        raise RuntimeError("Checkpoint changed during ranking")
    write_json(args.ranks, dict(native=native, full=full, step=updates,
                                checkpoint=digest, rounds=rounds,
                                seconds=time.monotonic() - started,
                                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    profile = subcommands.add_parser("profile")
    profile.add_argument("root", type=Path)
    inference = subcommands.add_parser("rank")
    for key in ("blind", "checkpoint", "ranks"):
        inference.add_argument(key, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    if args.command == "profile":
        select_threads(args.root)
    else:
        rank(args)


if __name__ == "__main__":
    main()
