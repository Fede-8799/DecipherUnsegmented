"""Combine the verified closing artifacts with the fixed 16:21 audit snapshot."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from checkpoint_probe import main as probe_states
from frozen_audit import frozen, main as probe_ranks, save
from prepare_dev import DEV_LABELS


def records(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def paired_greek(root, out):
    ids = (15872204029, 15876798397)
    cases = []
    for aid in ids:
        archive = root/"artifacts"/(str(aid)+".zip")
        manifest = {int(r["artifact"]):r["sha256"] for r in records(out/"pilot_archivi.csv")}
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest[aid]
        with zipfile.ZipFile(archive) as z:
            syn = json.loads(z.read("synthetic_manifest.json"))
            experiments = {step:json.loads(z.read("eval-%s.json"%step)) for step in (0,5,10,20)}
            cases.append((syn, experiments))
    assert cases[0][0]["underlying_train_sha256"] == cases[1][0]["underlying_train_sha256"]
    permitted = set(json.loads((root/"dev.json").read_bytes()))
    rows = []
    for step in (0,5,10,20):
        pair = [{row["id"]:row for row in exp[step]["rows"]} for _,exp in cases]
        assert set(pair[0]) == set(pair[1]) == permitted and len(permitted)==92
        keep = sorted(w for w in permitted if all(p[w]["reason"] is None for p in pair))
        for k in (1,5,10):
            a,b = [{w for w in keep if p[w]["rank"] is not None and p[w]["rank"]<=k} for p in pair]
            rows.append(dict(step=step,k=k,n=len(keep),alphabet=len(a),syllable=len(b),both=len(a&b),
                             alphabet_only=len(a-b),syllable_only=len(b-a)))
    (out/"greco_appaiato.json").write_text(json.dumps(dict(
        source_archives=ids,underlying_train_sha256=cases[0][0]["underlying_train_sha256"],
        observations=rows),indent=2)+"\n")


def run(root, tmp, out):
    tmp.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    probe_ranks(root,tmp)
    probe_states(root,tmp)
    local = root/"milestone-2750"
    lab = (root/"dev-labels.json").read_bytes()
    assert hashlib.sha256(lab).hexdigest() == DEV_LABELS
    sample = set("".join(json.loads((root/"sample10/train.json").read_bytes())))
    vocab = json.loads((root/"candidate_vocabulary.json").read_bytes())
    row, detailed = frozen(lambda n:(local/n).read_bytes(),"lag1","local@15867255255",json.loads(lab),sample,vocab)
    assert row["step"] == 2750 and row["checkpoint"] == json.loads((root/"lag1-2750/status.json").read_bytes())["checkpoint_sha256"]
    hist = records(tmp/"metrics.csv")
    hist.append(row); hist.sort(key=lambda r:(r["arm"],int(r["step"])))
    assert len({(r["arm"],int(r["step"])) for r in hist}) == len(hist) == 162
    save(tmp/"metrics.csv",hist)
    save(out/"metriche_complete.csv",hist)
    new = {("w000",2700),("w025",2800),("w075",2500),("lag1",2750)}
    news = {r["artifact"] for r in records(out/"nuovi_artefatti.csv")}
    def select(source, filename, extra=()):
        rows = records(tmp/source)+list(extra)
        found = [r for r in rows if (r["arm"],int(r["step"])) in new]
        save(out/filename,found)
        return found
    detailed_rows=select("frozen_analysis.csv","matrici_aggiunte.csv",[detailed])
    assert len(detailed_rows)==4
    all_raw = records(tmp/"frozen_analysis.csv") + [detailed]
    save(tmp/"frozen_analysis.csv",sorted(all_raw,key=lambda r:(r["arm"],int(r["step"]))))
    states=select("checkpoints.csv","stati_aggiunti.csv")
    assert len(states)==4
    select("phone_correspondences.csv","coppie_aggiunte.csv")
    select("decoder_cross.csv","costi_aggiunti.csv")
    save(out/"log_aggiunti.csv",[r for r in records(tmp/"training_logs.csv") if r["artifact"] in news])
    (out/"lag1_2750_manifest.json").write_bytes((local/"freeze.json").read_bytes())
    paired_greek(root,out)


if __name__=="__main__":
    run(*[Path(s).resolve() for s in sys.argv[1:]])
