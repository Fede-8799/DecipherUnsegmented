"""Read only logged numeric summaries from the nine closed pilot jobs."""
import json
import subprocess
import sys
from pathlib import Path

REPO = "Fede-8799/DecipherUnsegmented"
HERE = Path(__file__).resolve().parent


def collect(output):
    published = json.loads((HERE/"chiusura/pilot_aggregati.json").read_text())
    jobs = {r["job"]:(r["arm"],r["seed"]) for r in published}
    rows = []
    for job,(arm,seed) in jobs.items():
        content = subprocess.check_output(["gh","api","repos/"+REPO+"/actions/jobs/"+job+"/logs"]).decode("utf-8-sig")
        preflight = {}
        for line in content.splitlines():
            if " CAUSAL_PREFLIGHT " in line:
                preflight = json.loads(line[line.index("{"):])
            if " CAUSAL_EVAL " not in line and " CAUSAL_ORACLE " not in line:
                continue
            d = json.loads(line[line.index("{"):])
            rows.append(dict(job=job,arm=arm,seed=seed,step=d["step"],n=d["n"],evaluated=d["evaluated"],
                             in_vocabulary=d["gold_in_vocab"],top1=d["hits"]["1"],top5=d["hits"]["5"],top10=d["hits"]["10"],
                             blocked=d["blocked"],train_types=preflight.get("train_count"),
                             source_units=preflight.get("source_units"),ipa_types=preflight.get("native_candidate_count")))
    assert rows == published
    output.write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
