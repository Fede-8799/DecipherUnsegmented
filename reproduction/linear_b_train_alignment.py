"""Paired synthetic diagnostic: change only the alignment edge seen in training."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch

from linear_b_benchmark import write_json
from linear_b_causal_controls import evaluate
from mit2019.run import build_model
from mit2019.training import FlowTraining, Schedule


def fixture():
    syllables = [c + v for c in "κλμν" for v in "αειο"]
    glyphs = list(map(chr, range(0xE100, 0xE110)))
    random.Random(81924).shuffle(glyphs)
    mapping = dict(zip(syllables, glyphs))
    def form(parts):
        return "".join(mapping[p] for p in parts)
    rows = list(itertools.chain.from_iterable(itertools.product(syllables, repeat=k) for k in (2, 3)))
    random.Random(4112026).shuffle(rows)
    train, dev = rows[:74], rows[74:166]
    assert len(set(itertools.chain.from_iterable(train))) == len(syllables)
    assert not set(train) & set(dev)
    # Unpaired candidate pool includes hard one-syllable and three-phoneme
    # distractors as well as other full forms. No pairings enter training.
    vocab = sorted(set(syllables) | {"".join(t) for t in rows[:300]}
                   | {"".join(t)[:-1] for t in rows[:166]})
    return sorted(map(form, train)), vocab, sorted((form(t), form(t), {"".join(t)}, None) for t in dev)


def set_graph(model, base, reverse):
    if not reverse:
        model._update_fs = base
        return
    from dev_misc import g
    from xib.model.extract_model import DELETE_ID
    if not g.one2two:
        raise ValueError("Expected the pinned native one-to-two graph")

    def update(self, fs, costs, spans, i, j):
        if i < 2 or (i - 2, j - 1) not in fs:
            return base(fs, costs, spans, i, j)
        ids = spans.unit_id_seqs[:, j - 1]
        edges = []
        if (i - 1, j) in fs:
            edges.append(fs[i - 1, j] + costs.sub[:, i - 1, DELETE_ID].unsqueeze(-1))
        if (i - 1, j - 2) in fs:
            first = spans.unit_id_seqs[:, j - 2]
            edges.append(fs[i - 1, j - 2] + costs.ins[:, i - 1, ids] + costs.sub[:, i - 1, first])
        if (i - 1, j - 1) in fs:
            edges.append(fs[i - 1, j - 1] + costs.sub[:, i - 1, ids])
        edges.append(fs[i - 2, j - 1] + costs.sub[:, i - 2, ids] + costs.sub[:, i - 1, ids])
        values = torch.stack(edges, dim=-1)
        fs[i, j] = ((torch.nn.functional.softmin(values, dim=-1) * values).sum(-1)
                    if g.use_softmin else values.min(-1).values)
    model._update_fs = MethodType(update, model)


def gate(model, native, glyphs, lengths):
    from types import SimpleNamespace
    from xib.model.extract_model import DELETE_ID
    # Native and variant must agree on one-phoneme rows; on a single
    # sign the added edge must beat the path with a forced deletion.
    model.eval()
    spans = SimpleNamespace(unit_id_seqs=glyphs[:1, :1].rename("viable", "len_w"),
        lengths=torch.tensor([1]).rename("viable"), starts=torch.tensor([0]).rename("viable"))
    width = max(int(glyphs.max()) + 1, DELETE_ID + 1)
    data = torch.full((2, 2, width), 6.0)
    data[:, :, int(glyphs[0, 0])] = 1.0
    sub = data.requires_grad_().rename("vocab", "length", "lost_unit")
    ins = torch.full_like(sub, 10.0)
    costs = SimpleNamespace(sub=sub, ins=ins)
    lens = torch.tensor([1, 2]).rename("vocab")
    set_graph(model, native, False)
    a = model._get_matches(costs, spans, lens).ll.rename(None).detach()
    set_graph(model, native, True)
    b = model._get_matches(costs, spans, lens).ll.rename(None)
    torch.testing.assert_close(a[0], b[0].detach())
    assert float(b[1]) > float(a[1]) + 3, (a, b)
    b[1].sum().backward()
    assert torch.isfinite(data.grad).all() and data.grad[1, :, int(glyphs[0, 0])].abs().min() > 0
    set_graph(model, native, False)
    print("PAIRED_GRAPH_GATE_PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("native", "reverse"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    assert 1 <= a.steps <= 20
    a.out.mkdir(parents=True, exist_ok=False)
    root = a.out
    train, vocab, dev = fixture()
    alias = {c: c for c in vocab}
    args = SimpleNamespace(out=root, seed=a.seed, band=20, threads=a.threads,
                           edit_penalty=3.5, norm_ratio=.2)
    model, glyphs, lengths, identity, charset = build_model(args, train, vocab)
    native = model._update_fs
    gate(model, native, glyphs, lengths)
    set_graph(model, native, a.arm == "reverse")
    schedule = Schedule(300, 10, 37, 7, 2, 0, 8, .005, "lag2")
    trainer = FlowTraining(model, glyphs, lengths, identity["ipa_forms"], schedule, a.seed)

    def digest(values):
        return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.rename(None).detach().contiguous().cpu().numpy().tobytes())
    manifest = dict(arm=a.arm, seed=a.seed, steps=a.steps, train_n=len(train), dev_n=len(dev),
                    candidates_n=len(vocab), train_sha=digest(train), vocab_sha=digest(vocab),
                    dev_sha=digest([(w, sorted(g)) for w, _, g, _ in dev]),
                    initial_weights_sha=h.hexdigest(), train_graph=a.arm,
                    eval_graphs=["native", "reverse"], band=20, ins_del_cost=3.5,
                    evaluation="held-out completely synthetic words; no Linear B data")
    write_json(root / "manifest.json", manifest)
    print("PAIRED_MANIFEST", json.dumps(manifest, sort_keys=True), flush=True)

    def score(step):
        state = torch.get_rng_state()
        try:
            # Both checkpoints get both decoders. Compare arms under the SAME
            # decoder to separate learned weights from decoding alone.
            for graph in ("native", "reverse"):
                set_graph(model, native, graph == "reverse")
                a.out = root / graph
                a.out.mkdir(exist_ok=True)
                evaluate(a, model, identity, charset, dev, alias, step)
        finally:
            set_graph(model, native, a.arm == "reverse")
            torch.set_rng_state(state)

    score(0)
    for step in sorted({s for s in (5, 10, a.steps) if s <= a.steps}):
        trainer.run(lambda: None, step)
        assert trainer.updates == step
        score(step)
        write_json(root / "status.json", {"updates": step})
    print("PAIRED_TRAINING_COMPLETE", a.arm, a.seed, flush=True)


if __name__ == "__main__":
    main()
