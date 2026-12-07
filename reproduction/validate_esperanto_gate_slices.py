import hashlib
import json
from pathlib import Path
import sys


def validate(root, training_manifest):
    reports = [
        json.loads((root / f"epo-early-gate-etym-epo-slice-{i}" / "early" / "early-gate.json").read_text())
        for i in range(2)
    ]
    first, second = reports
    for key in ("step", "reference", "selection", "manifest_sha256", "next_batches", "vocabulary_sha256"):
        assert first[key] == second[key], key
    assert first["step"] == 0 and first["reference"] == "epo"
    assert first["manifest_sha256"] == hashlib.sha256(training_manifest.read_bytes()).hexdigest()
    assert {split: value["total"] for split, value in first["selection"].items()} == {
        "calibration": 1000, "holdout": 5000,
    }
    for shard, report in enumerate(reports):
        assert report["shard"] == shard and report["missing"] == []
        for split, selection in report["selection"].items():
            summary = report["summary"][split]
            assert selection["total"] > 0
            assert summary["rows"] == (selection["total"] + 1 - shard) // 2
            assert summary.get("lost_previously_valid", 0) == 0
            assert summary.get("new_all_gold", 0) == summary["sampled_annotated"]
    for split in first["selection"]:
        left, right = [report["summary"][split] for report in reports]
        assert left["available_annotated"] == right["available_annotated"]
        assert left["sampled_annotated"] + right["sampled_annotated"] == left["available_annotated"]
    print("EARLY_GATE_PASS etym-epo (both slices)", flush=True)


if __name__ == "__main__":
    validate(Path(sys.argv[1]), Path(sys.argv[2]))
