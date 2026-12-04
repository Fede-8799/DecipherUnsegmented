"""Validate paired runs and export the same-decoder comparison."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    root = a.directory
    read = lambda name: json.loads((root / name).read_text())
    native, reverse = (read(arm + "/manifest.json") for arm in ("native", "reverse"))
    assert [m["train_graph"] for m in (native, reverse)] == ["native", "reverse"]
    assert {k: v for k, v in native.items() if k not in ("arm", "train_graph")} == {
        k: v for k, v in reverse.items() if k not in ("arm", "train_graph")}
    steps = sorted({s for s in (0, 5, 10, native["steps"]) if s <= native["steps"]})
    with (root / "paired.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["seed", "step", "evaluation_graph", "k", "n", "native_hits", "reverse_hits", "delta_hits"])
        for step in steps:
            for graph in ("native", "reverse"):
                m = [read(f"{arm}/{graph}/eval-{step}.json") for arm in ("native", "reverse")]
                assert sorted(r["id"] for r in m[0]["rows"]) == sorted(r["id"] for r in m[1]["rows"])
                assert all(t["summary"]["n"] == 92 and t["summary"]["evaluated"] == 92 for t in m)
                if step == 0:
                    assert sorted(m[0]["rows"], key=lambda r: r["id"]) == sorted(m[1]["rows"], key=lambda r: r["id"])
                for k in ("1", "5", "10"):
                    x, y = (t["summary"]["hits"][k] for t in m)
                    w.writerow([native["seed"], step, graph, k, 92, x, y, y - x])
    print("PAIRED_IDENTITY_AND_REPORT_PASS", native["seed"])


if __name__ == "__main__":
    main()
