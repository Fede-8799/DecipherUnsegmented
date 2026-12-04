"""Restore exact audit archives from GitHub Actions into a separate evidence directory."""
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "Fede-8799/DecipherUnsegmented"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def restore(root):
    archives, lists = root/"artifacts", root/"sources"
    archives.mkdir(parents=True, exist_ok=True)
    lists.mkdir(exist_ok=True)
    by_run = defaultdict(list)
    for name in ("artifacts.csv", "gothic_artifacts.csv"):
        with (HERE/name).open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            aid = int(row["artifact"])
            path = archives/(str(aid)+".zip")
            if not path.exists():
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as out:
                    subprocess.run(["gh","api","repos/"+REPO+"/actions/artifacts/"+str(aid)+"/zip"], stdout=out, check=True)
                if digest(tmp) != row["sha256"]:
                    raise ValueError("Archive hash mismatch: "+str(aid))
                tmp.replace(path)
            if digest(path) != row["sha256"]:
                raise ValueError("Archive hash mismatch: "+str(aid))
            if name == "artifacts.csv":
                by_run[row["run"]].append(dict(id=aid, name=row["name"], digest="sha256:"+row["sha256"]))
    for run, entries in by_run.items():
        (lists/("artifacts-"+run+".json")).write_text(json.dumps(entries))
    evidence = root/"lag1-2650"
    evidence.mkdir(exist_ok=True)
    with zipfile.ZipFile(archives/"15853859688.zip") as z:
        for name in ("sample.json","status.json","checkpoint.pt"):
            (evidence/name).write_bytes(z.read(name))


if __name__ == "__main__":
    restore(Path(sys.argv[1]).resolve())
