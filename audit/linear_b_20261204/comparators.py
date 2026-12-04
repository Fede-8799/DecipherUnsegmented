"""Re-read published aggregate results only for Gothic and the earlier full-train dev trial."""
import json
import sys
import zipfile
from pathlib import Path


def collect(root, out):
    def get(aid, member):
        with zipfile.ZipFile(root/"artifacts"/(str(aid)+".zip")) as z:
            return json.loads(z.read(member))
    rows = []
    paired = get(15846553039, "comparison.json")
    assert all(a["batches_sha256"] == b["batches_sha256"] and a["step"] == b["step"]
               for a, b in zip(paired["control"], paired["modified"]))
    for arm, series in paired.items():
        for r in series:
            if r["step"] in (0,1000,3000):
                rows.append(dict(artifact=15846553039, profile="400x1", branch=arm, step=r["step"],
                                 prefix_native=r["native"]["A@10"]["matches"], prefix_C=r["C"]["A@10"]["matches"],
                                 denominator=r["native"]["A@10"]["eligible_gold"]))
    for aid in (15754175861,15752610475,15768677499,15767048524):
        data = get(aid, "summary.json")
        if "metrics" in data:
            d = data["metrics"]["B"]
            exact, prefix, total = d["exact"][-1], d["prefix"][-1], data["all_gold"]
            method = "B"
        else:
            d = data["results"]["A"]
            exact, prefix = [d[key]["A@10"]["matches"] for key in ("exact","prefix")]
            total, method = data["denominator"], "A"
        rows.append(dict(artifact=aid, profile=data["profile"], method=method, step=3000,
                         exact=exact, prefix=prefix, denominator=total))
    short = []
    for mode in ("lag1", "lag2"):
        for seed in range(74823,74827):
            r = get(15630952092, "frozen-%s-%s.json" % (mode,seed))
            short.append(dict(variant=mode,seed=seed,checkpoint=r["checkpoint"],
                              hits=r["full"]["lexical"]["hits"],eligible=r["full"]["lexical"]["covered"]))
    out.write_text(json.dumps(dict(gothic=rows,linear_b_full_train_step50=short), indent=2)+"\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
