"""Restore exact audit archives from GitHub Actions into a separate evidence directory."""
import argparse
import csv
import hashlib
import json
import subprocess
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


def restore(root, closing=False):
    archives, lists = root/"artifacts", root/"sources"
    archives.mkdir(parents=True, exist_ok=True)
    lists.mkdir(exist_ok=True)
    by_run = defaultdict(list)
    catalogs = ["artifacts.csv", "gothic_artifacts.csv"]
    if closing:
        catalogs.extend(["chiusura/nuovi_artefatti.csv", "chiusura/pilot_archivi.csv"])
    for name in catalogs:
        with (HERE/name).open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if name.endswith("pilot_archivi.csv") and not row["name"].startswith("causal-greek-"):
                continue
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
            if name in ("artifacts.csv", "chiusura/nuovi_artefatti.csv"):
                by_run[row["run"]].append(dict(id=aid, name=row["name"], digest="sha256:"+row["sha256"]))
    for run, entries in by_run.items():
        (lists/("artifacts-"+run+".json")).write_text(json.dumps(entries))
    local_states = [(2650,15853859688)]
    if closing:
        local_states.append((2750,15867255255))
    for step, artifact in local_states:
        evidence = root/("lag1-%d" % step)
        evidence.mkdir(exist_ok=True)
        with zipfile.ZipFile(archives/("%d.zip" % artifact)) as z:
            for name in ("sample.json","status.json","checkpoint.pt"):
                (evidence/name).write_bytes(z.read(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--closing", action="store_true")
    args = parser.parse_args()
    restore(args.root.resolve(), args.closing)
