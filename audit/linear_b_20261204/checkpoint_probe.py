"""Inspect saved weights and logs. No optimization. Run with the pinned CPU environment."""
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mit2019.run import prepare_model
from prepare_dev import DEV_LABELS

LOG = re.compile(r"update=(\d+) round=(\d+) epoch=(\d+) loss=([^ ]+) nll=([^ ]+) alignment=([^ ]+) grad_norm=(\S+)")


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dev_anchors(labels, identity):
    """First sign with a standard V or CV reading and the same initial IPA in a published dev answer."""
    roman = dict(zip("aeiou", ["ɑ", "e", "i", "o", "u"]))
    target = {w: form for aliases, form in zip(identity["greek_aliases"], identity["ipa_forms"]) for w in aliases}
    lost = set(identity["source_charset"])
    pairs = set()
    for word, refs in labels.items():
        glyph = word[0]
        reading = unicodedata.name(glyph).split()[-1].lower()
        if glyph not in lost or not re.fullmatch("[dkmnpqrstwjz]?[aeiou]", reading):
            continue
        units = tuple(roman.get(c, c) for c in reading)
        if any(tuple(target[y][:len(units)]) == units for y in refs):
            pairs.update((u, glyph) for u in units)
    return sorted(pairs)


def main(root, out):
    gold_path = root / "dev-labels.json"
    assert hashlib.sha256(gold_path.read_bytes()).hexdigest() == DEV_LABELS
    labels = json.loads(gold_path.read_text())
    archives = []
    for p in (root / "sources").glob("artifacts-*.json"):
        if not p.stem[len("artifacts-"):].isdigit():
            continue
        for a in json.loads(p.read_text()):
            path = root / "artifacts" / (str(a["id"]) + ".zip")
            if path.exists() and a["name"].startswith("checkpoint-"):
                archives.append((a, path))
    rows, logs, anchor_rows = [], [], []
    model = None
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        for art, path in sorted(archives, key=lambda pair: pair[0]["id"]):
            assert "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == art["digest"]
            with zipfile.ZipFile(path) as z:
                status = json.loads(z.read("status.json"))
                content = z.read("checkpoint.pt")
                digest = hashlib.sha256(content).hexdigest()
                assert digest == status["checkpoint_sha256"]
                state = torch.load(io.BytesIO(content), map_location="cpu")
                text = z.read(next(n for n in z.namelist() if n.endswith(".log"))).decode()
            i, t = state["identity"], state["trainer"]
            arm = art["name"].split("-")[1] if art["name"].count("-") == 2 else "lag1"
            assert t["updates"] == status["updates"] and t["schedule"] == status["schedule"]
            if model is None:
                args = {k: i[k] for k in ("seed", "threads", "band", "edit_penalty", "norm_ratio")}
                model, _, _, actual = prepare_model(SimpleNamespace(blind=root / "sample10", out=Path(tmp), **args))
                anchors = dev_anchors(labels, i)
            assert actual == i
            model.load_state_dict(t["model"], strict=True)
            model.eval()
            known = model.get_known_unit_emb(model.vocab).rename(None)
            lost = model.get_lost_unit_emb(known).rename(None)
            matrix = (known @ lost.T / model.temperature).softmax(dim=1).numpy()
            np.testing.assert_allclose(matrix.sum(1), 1., atol=1e-6)
            kindex, lindex = i["known_charset"].index, i["source_charset"].index
            values = []
            for u, g in anchors:
                v = float(matrix[kindex(u), lindex(g)])
                values.append(v)
                anchor_rows.append(dict(arm=arm, step=t["updates"], known_ipa=u, glyph=g,
                                        unicode_reading=unicodedata.name(g).split()[-1], probability=v))
            # Conditional null: exclude the structural delete column and randomize the indicated sign.
            null = np.mean([matrix[kindex(u), 1:].mean() for u, g in anchors])
            flow = t["flow"]
            logrows = LOG.findall(text)
            assert logrows and int(logrows[-1][0]) == t["updates"]
            for step, rnd, epoch, loss, nll, align, grad in logrows:
                logs.append(dict(arm=arm, artifact=art["id"], step=int(step), round=int(rnd),
                                 epoch=int(epoch), loss=float(loss), nll=float(nll),
                                 alignment=float(align), grad_norm=float(grad)))
            rows.append(dict(arm=arm, step=t["updates"], artifact=art["id"], checkpoint=digest,
                             rounds_completed=t["rounds_done"], epoch_in_round=t["epochs_done"],
                             adam_steps=int(max(v["step"] for v in t["optimizer"]["state"].values())),
                             flow_mass=float(flow.sum()), source_mass_over_05=int((flow.sum(1)>.5).sum()),
                             target_mass_over_05=int((flow.sum(0)>.5).sum()),
                             effective_sources=float(flow.sum()**2/(flow.sum(1)**2).sum()),
                             effective_targets=float(flow.sum()**2/(flow.sum(0)**2).sum()),
                             fallbacks=sum(h["full_graph_fallback"] for h in t["history"]),
                             anchors=len(values), phone_p_mean=np.mean(values), phone_p_median=np.median(values),
                             permuted_sign_mean=null, delete_mean=float(matrix[1:,0].mean()),
                             mean_end_log_loss=float(logrows[-1][3])))
    table(out / "checkpoints.csv", rows)
    table(out / "phone_correspondences.csv", anchor_rows)
    table(out / "training_logs.csv", logs)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
