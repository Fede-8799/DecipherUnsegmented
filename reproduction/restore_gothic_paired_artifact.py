"""Bootstrap only from the allowlisted, verified artifacts of run 47122051456."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

RUN = 47122051456
REPO = "Fede-8799/DecipherUnsegmented"
HEAD = "23e454ee3580c38b46db7690f9e06792c90a676a"
STATE = {"checkpoint.pt", "pilot-status.json", "SHA256SUMS"}
INITIAL = {"initial.json", "step-zero.json"}
SOURCES = {
    "native-400x1": (15743614583, "gothic-state-native-400x1-200", "794459d404ed66acbfe4c87856fc49daea146d554412e465b76d183205037443"),
    "span-upper-tail": (15745017269, "gothic-state-span-upper-tail-200", "6a260116ab7e0926256596fe664aaf576c7f5c03bfb9b5951a950a30544341ff"),
    "initial": (15733187439, "gothic-step-zero", "3354bef70dd38f972c9997fb9596f6e3e82c5ec79255631e2ab0ec5c27016d0e"),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(raw, expected_files):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members = z.infolist()
        if (set(z.namelist()) != expected_files or len(members) != len(expected_files)
                or any(m.is_dir() or m.file_size > 20_000_000 or
                       (m.external_attr >> 16) & 0o170000 == 0o120000 for m in members)):
            raise ValueError("unexpected archive contents")
        blobs = {m.filename: z.read(m) for m in members}
    if expected_files == STATE:
        checks = {}
        for line in blobs["SHA256SUMS"].decode("ascii").splitlines():
            m = re.fullmatch(r"([a-f0-9]{64})  (checkpoint\.pt|pilot-status\.json)", line)
            if not m or m[2] in checks:
                raise ValueError("invalid or duplicate checkpoint digest entry")
            checks[m[2]] = m[1]
        if checks.keys() != STATE - {"SHA256SUMS"} or any(digest(blobs[f]) != sha for f, sha in checks.items()):
            raise ValueError("checkpoint digest mismatch")
        summary = json.loads(blobs["pilot-status.json"])
        if summary["completed_steps"] != 200 or summary["configuration"]["random_seed"] != 83017:
            raise ValueError("unexpected checkpoint metadata")
    return blobs


def main(role, dest):
    artifact_id, name, sha = SOURCES[role]
    endpoint = f"https://api.github.com/repos/{REPO}/actions/artifacts/{artifact_id}"
    cmd = ["curl", "--fail", "--silent", "--show-error", "--retry", "2", "--max-time", "90",
           "--header", "Authorization: Bearer " + os.environ["GH_TOKEN"],
           "--header", "Accept: application/vnd.github+json"]
    metadata = json.loads(subprocess.check_output(cmd + [endpoint]))
    run = metadata["workflow_run"]
    if (metadata["id"] != artifact_id or metadata["name"] != name or metadata["expired"]
            or run["id"] != RUN or run["head_sha"] != HEAD or run["head_branch"] != "reproduction/gothic-paired-span-from-zero"
            or metadata["digest"] != "sha256:" + sha):
        raise ValueError("unexpected artifact provenance")
    # curl does not forward Authorization to the redirected download host.
    raw = subprocess.check_output(cmd + ["--location", endpoint + "/zip"])
    if digest(raw) != sha:
        raise ValueError("archive SHA-256 mismatch")
    blobs = verify(raw, INITIAL if role == "initial" else STATE)
    dest = Path(dest)
    dest.mkdir(exist_ok=False)
    for filename, data in blobs.items():
        (dest / filename).write_bytes(data)
    print("PINNED_ARTIFACT_GATE_PASS", role, artifact_id, sha, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
