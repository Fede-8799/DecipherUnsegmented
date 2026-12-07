"""Record numerical deltas without using them as a launch gate."""
import json
from pathlib import Path
import sys

import numpy as np


def summary(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("Incompatible tensor pair")
    a, b = (value.astype(np.float64).ravel() for value in (left, right))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite values in comparison")
    if not len(a):
        raise ValueError("Empty tensor pair")
    diff = np.abs(a-b)
    relative = diff / np.maximum(np.abs(a), 1e-12)
    return dict(elements=len(a), max_abs=float(diff.max()), max_relative=float(relative.max()),
                absolute_p50_p90_p99=np.quantile(diff, [.5,.9,.99]).tolist(),
                relative_p50_p90_p99=np.quantile(relative, [.5,.9,.99]).tolist(),
                beyond_reference_tolerance=int((diff > 1e-6 + 1e-5*np.abs(a)).sum()))


def smoke(distributed, serial):
    result = dict(scope="one update, diagnostic", tensors={})
    dv, sv = [json.loads((d/"smoke-value.json").read_text()) for d in (distributed, serial)]
    if dv["optimizer"]["param_groups"] != sv["optimizer"]["param_groups"]:
        raise ValueError("Incompatible SGD configuration")
    result["same_rng"] = dv["rng"] == sv["rng"]
    result["same_optimizer_state"] = dv["optimizer"] == sv["optimizer"]
    result["loss_delta"] = dv["loss"]-sv["loss"]
    result["gradient_norm_delta"] = dv["gradient_norm"]-sv["gradient_norm"]
    with np.load(distributed/"smoke-tensors.npz",allow_pickle=False) as actual, np.load(serial/"smoke-tensors.npz",allow_pickle=False) as expected:
        if set(actual) != set(expected):
            raise ValueError("Smoke traces have different parameters")
        for name in ("initial", "scores", "gradient_raw", "gradient_clipped", "updated"):
            keys = sorted(key for key in actual if key.startswith(name + "."))
            if not keys or any(actual[key].shape != expected[key].shape or actual[key].dtype != expected[key].dtype for key in keys):
                raise ValueError(f"Invalid trace group {name}")
            tensors = [np.concatenate([source[key].ravel() for key in keys]) for source in (expected, actual)]
            result["tensors"][name] = summary(*tensors)
    result["passes_reference_tolerance"] = all(not row["beyond_reference_tolerance"] for row in result["tensors"].values())
    timing = json.loads((distributed/"timing.json").read_text())
    seconds = timing["updates"][0]["update_seconds"]
    result["timing"] = timing
    result["projected_update_seconds_4200"] = 4200*seconds
    result["projection_scope"] = "one measured update including artifact waits; excludes block startup, audits and queueing"
    (distributed/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("GOTHIC_SMOKE_DIAGNOSTIC", json.dumps(result), flush=True)


def endpoint(distributed, serial, out):
    import torch
    from rank import CORPUS, VOCAB, digest
    md = json.loads((distributed/"distributed.json").read_text())
    assert md["step"] == 4200 and md["protocol"] == "gothic-vocab-83017-v1"
    assert (md["vocab"], md["corpus"], md["seed"], md["ranks"]) == (VOCAB, CORPUS, 83017, 6)
    for name, checksum in md["files"].items():
        assert digest(distributed/name) == checksum
    assert digest(serial/"checkpoint.pt") == "90fd9d12d552e292b45c468c7c0d2c9c91c6cd6519d051f8265abff18b613b85"
    reference, actual = [torch.load(root/"checkpoint.pt", map_location="cpu") for root in (serial, distributed)]
    assert reference["step"] == actual["step"] == 4200 and reference["phase"] == actual["phase"] == "post_step"
    assert reference["manifest"] == actual["manifest"]
    assert set(reference["model"]) == set(actual["model"])
    arrays = lambda tensor: tensor.detach().cpu().rename(None).numpy()
    layer_metrics = {}
    for name, tensor in reference["model"].items():
        if isinstance(tensor, torch.Tensor):
            layer_metrics[name] = summary(arrays(tensor),arrays(actual["model"][name]))
    ref_opt, new_opt = reference["optimizer"], actual["optimizer"]
    if ref_opt["param_groups"] != new_opt["param_groups"]:
        raise ValueError("Endpoint SGD configuration mismatch")
    result = dict(step=4200, lineage=md, layers=layer_metrics,
                  same_sgd_state=ref_opt["state"] == new_opt["state"],
                  same_batch_digest=reference["batch_digest"] == actual["batch_digest"],
                  same_next_batches=reference["next_batch_sha256"] == actual["next_batch_sha256"],
                  shared_tolerance={"atol":1e-6,"rtol":1e-5},
                  audit={})
    if not result["same_batch_digest"] or not result["same_next_batches"]:
        raise ValueError("Structural batch-order mismatch at final checkpoint")
    for name, state in (("serial", reference), ("replica", actual)):
        result["audit"][name] = {
            step: entry["blind_span_top_k"] for step, entry in state["summary"]["evaluations"].items()
            if "blind_span_top_k" in entry
        }
    (out/"endpoint.json").write_text(json.dumps(result,indent=2)+"\n")
    make_plot(result["audit"],out/"audit-c-training.png")


def make_plot(audit,path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    common = sorted(set(audit["serial"]) & set(audit["replica"]), key=lambda x:int(x.rsplit("_",1)[1]))
    if not common:
        raise ValueError("There were no corresponding score steps")
    fig, axes = plt.subplots(3,1,sharex=True,figsize=(9,7))
    for k, ax in zip((1,5,10), axes):
        key = "A@"+str(k)
        for series,label,color in (("serial","Seriale","#3c337f"),("replica","Sei runner","#007a67")):
            ax.plot([int(x.rsplit("_",1)[1]) for x in common], [100*audit[series][x][key]["accuracy"] for x in common],color=color,label=label)
        ax.set_ylabel(f"Top {k} (%)")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Aggiornamenti")
    fig.suptitle("Gotico Nativo 83017 · Audit C sul corpus di training")
    fig.tight_layout()
    fig.savefig(path,dpi=145)


if __name__ == "__main__":
    op,*argv = sys.argv[1:]
    if op not in ("smoke","endpoint"):
        raise ValueError("Unknown comparison")
    (smoke if op == "smoke" else endpoint)(*(Path(x) for x in argv))
