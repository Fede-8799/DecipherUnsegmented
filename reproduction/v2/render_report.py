"""Publish measured outcomes alongside the immutable configuration."""
import json
import os
from pathlib import Path

root = Path(os.environ["V2"]) / "results"
read = lambda name: json.loads((root / name).read_text())
cfg = read("frozen.json")
repo = "https://github.com/" + os.environ["GITHUB_REPOSITORY"]
run = os.environ["GITHUB_RUN_ID"]
lines = [
    "# Linear B v2 · Validation results",
    "",
    f"[Source commit]({repo}/commit/{cfg['source_commit']}) · [Training workflow]({repo}/actions/runs/{run})",
    "",
    "| Frozen band | Reachable / 92 | Whole-word Top 1 / 5 / 10 (hits) | Random Top 10 | MRR | Native coverage / 92 | Seconds | Peak RSS (MiB) |",
    "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
]
for width in (2, 4, 5):
    row = read(f"band-{width}.json")
    full = row["full"]
    hits = " / ".join(str(full["hits"][str(k)]) for k in (1, 5, 10))
    lines.append(f"| ±{width} | {full['reachable']} | {hits} | {full['conditional_random']['10']:.2%} | "
                 f"{full['mrr']:.5f} | {row['native']['covered']} | {row['seconds']:.1f} | {row['peak_rss_mib']:.0f} |")
lines += ["", "| Weight | Step | Lexical MRR | Random MRR | Native MRR | Top 10 hits | Peak training RSS (MiB) |",
          "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
for weight in (100, 10, 0):
    r = read(f"regularizer-{weight}.json")
    ram = int((root / f"training-rss-kib-{weight}.txt").read_text().strip()) / 1024
    lines.append(f"| {weight} | {r['step']} | {r['full']['mrr']:.5f} | {r['full']['conditional_random_mrr']:.5f} | "
                 f"{r['native']['mrr']:.5f} | {r['full']['hits']['10']} | {ram:.0f} |")
lines.extend(["", f"Selected weight **{cfg['bij']}**. All three arms used ten updates and one seed. "
              "The development set was also used for selection. The observed ordering is exploratory.",
              "", "The DP fixtures passed for three bands. See the per-band JSON for error bounds, "
              "and resume.log for the comparison of weights, optimizer, RNG and sampler.",
              "", f"[Persistent training checkpoints and development scores]({repo}/tree/reproduction/linear-b-v2-checkpoints-{run})."])
(root / "VALIDATION.md").write_text("\n".join(lines) + "\n")
