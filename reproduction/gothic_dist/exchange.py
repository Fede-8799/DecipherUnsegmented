"""Six ordered partitions of native edit DP, one objective and SGD on rank zero."""
import copy
import hashlib
import os
import socket
import time
from types import SimpleNamespace

import numpy as np
import torch

RANKS = 6
VOCAB = 633
COST_KEYS = ("sub", "ins", "starts", "span_lengths", "units", "lengths", "meta")
SCORE_KEYS = ("scores",)
VJP_KEYS = ("sub", "ins", "unused")
ACK_KEYS = ("ok",)


def bounds(rank):
    width, extra = divmod(VOCAB, RANKS)
    start = rank * width + min(rank, extra)
    return slice(start, start + width + (rank < extra))


def plain(t):
    return t.detach().rename(None).contiguous().cpu().numpy()


def tag(step, phase, rank=None):
    return f"s{step}-{phase}" + ("" if rank is None else f"-r{rank}")


def finite(x, label):
    if not bool(torch.isfinite(x.rename(None)).all()):
        raise ValueError(f"Nonfinite {label}")


def cohort(box, rank):
    local = "GOTHIC_LOCAL_RELAY" in os.environ and "GOTHIC_RELAY_URL" not in os.environ
    host = socket.gethostname() + (f"-local-{rank}" if local else "")
    identity = hashlib.sha256(host.encode()).digest()
    name = f"hello-r{rank}"
    box.send(name, identity=np.frombuffer(identity, dtype=np.uint8))
    if rank == 0:
        membership = [box.receive(f"hello-r{r}", ("identity",))["identity"].tobytes() for r in range(RANKS)]
        if len(set(membership)) != RANKS:
            raise ValueError("The cohort did not have six distinct hosts")
        box.send("ready", ok=np.array([1], dtype=np.uint8))
    else:
        box.receive("ready", ACK_KEYS)
    box.delete(name)


def run_native_dp(native, costs, spans, lengths):
    sub = torch.as_tensor(costs["sub"]).clone().requires_grad_()
    ins = torch.as_tensor(costs["ins"]).clone().requires_grad_()
    if sub.dtype != torch.float32 or ins.shape != sub.shape or ins.dtype != sub.dtype:
        raise ValueError("Expected native float32 edit costs")
    named = SimpleNamespace(
        sub=sub.refine_names("vocab", "length", "lost_unit"),
        ins=ins.refine_names("vocab", "length", "lost_unit"),
    )
    scores = native(named, spans, lengths).ll.rename(None)
    finite(scores, "vocabulary scores")
    return scores, (sub, ins)


def differentiate(scores, leaves, cotangent):
    if cotangent.shape != scores.shape or cotangent.dtype != scores.dtype:
        raise ValueError("Mismatched score gradient")
    grads = torch.autograd.grad(scores, leaves, cotangent, allow_unused=True)
    for gradient in grads:
        if gradient is not None:
            finite(gradient, "edit-cost gradient")
    return grads


class RankZero:
    def __init__(self, box, start, end):
        self.box = box
        self.step = start
        self.end = end
        self.latency = []

    def matches(self, model, native, costs, spans, lengths):
        step = self.step
        if step >= self.end or costs.sub.size("vocab") != VOCAB:
            raise ValueError("Invalid global update or vocabulary")
        box = self.box
        started = time.monotonic()
        src_sub, src_ins = costs.sub.rename(None), costs.ins.rename(None)

        class RemoteDP(torch.autograd.Function):
            @staticmethod
            def forward(ctx, sub, ins):
                packet = dict(
                    sub=plain(sub), ins=plain(ins), starts=plain(spans.starts),
                    span_lengths=plain(spans.lengths), units=plain(spans.unit_id_seqs),
                    lengths=plain(lengths), meta=np.array([model.ins_del_cost], dtype=np.float64),
                )
                box.send(tag(step, "cost"), **packet)
                part = bounds(0)
                with torch.enable_grad():
                    scores, leaves = run_native_dp(
                        native, {k: packet[k][part] for k in ("sub", "ins")}, spans, lengths[part]
                    )
                score_parts = [scores.detach()]
                for rank in range(1, RANKS):
                    incoming = torch.from_numpy(box.receive(tag(step, "score", rank), SCORE_KEYS)["scores"])
                    stripe = bounds(rank)
                    if incoming.shape != (stripe.stop - stripe.start, scores.shape[1]) or incoming.dtype != scores.dtype:
                        raise ValueError(f"Incompatible scores from rank {rank}")
                    score_parts.append(incoming)
                ctx.leaves, ctx.scores, ctx.width = leaves, scores, scores.shape[1]
                return torch.cat(score_parts)

            @staticmethod
            def backward(ctx, grad):
                if grad.shape != (VOCAB, ctx.width):
                    raise ValueError("Invalid global vocabulary cotangent")
                finite(grad, "global score gradients")
                box.send(tag(step, "cotangent"), scores=plain(grad))
                grads = [differentiate(ctx.scores, ctx.leaves, grad[bounds(0)])]
                for rank in range(1, RANKS):
                    packet = box.receive(tag(step, "vjp", rank), VJP_KEYS)
                    stripe = bounds(rank)
                    part = []
                    if packet["unused"].shape != (2,) or packet["unused"].dtype != np.uint8 or not set(packet["unused"].tolist()) <= {0, 1}:
                        raise ValueError("Malformed usage mask")
                    for col, (key, original) in enumerate((("sub", src_sub), ("ins", src_ins))):
                        got = torch.from_numpy(packet[key])
                        if got.shape != original[stripe].shape or got.dtype != original.dtype:
                            raise ValueError(f"Incompatible {key} gradient from rank {rank}")
                        if packet["unused"][col] and int(torch.count_nonzero(got)):
                            raise ValueError("Nonzero gradient marked unused")
                        part.append(None if packet["unused"][col] else got)
                    grads.append(part)
                box.delete(tag(step, "cost"))
                box.delete(tag(step, "cotangent"))
                merged = []
                for col, original in enumerate((src_sub, src_ins)):
                    pieces = [part[col] for part in grads]
                    if all(piece is None for piece in pieces):
                        merged.append(None)
                    else:
                        pieces = [torch.zeros_like(original[bounds(rank)]) if piece is None else piece
                                  for rank, piece in enumerate(pieces)]
                        merged.append(torch.cat(pieces))
                return tuple(merged)

        from xib.model.extract_model import Matches
        value = RemoteDP.apply(src_sub, src_ins)
        self.latency.append({"step": step+1, "score_seconds": time.monotonic()-started})
        return Matches(value.refine_names("vocab", "viable"), None)

    def complete(self, seconds):
        self.step += 1
        item = self.latency[-1]
        if item["step"] != self.step:
            raise ValueError("Training did not execute exactly one routed DP")
        item["update_seconds"] = seconds


def worker(box, rank, start, end, native_model):
    cohort(box, rank)
    stripe = bounds(rank)
    previous = None
    for step in range(start, end):
        packet = box.receive(tag(step, "cost"), COST_KEYS)
        if previous is not None:
            box.delete(previous)
        if packet["sub"].shape[0] != VOCAB or packet["ins"].shape != packet["sub"].shape or packet["lengths"].shape != (VOCAB,):
            raise ValueError("Invalid update manifest or vocabulary")
        if packet["meta"].shape != (1,):
            raise ValueError("Missing native edit cost")
        native_model.ins_del_cost = float(packet["meta"][0])
        spans = SimpleNamespace(starts=torch.from_numpy(packet["starts"]).refine_names("viable"),
                                lengths=torch.from_numpy(packet["span_lengths"]).refine_names("viable"),
                                unit_id_seqs=torch.from_numpy(packet["units"]).refine_names("viable", "length"))
        lengths = torch.from_numpy(packet["lengths"][stripe]).refine_names("vocab")
        scores, leaves = run_native_dp(native_model._get_matches,
                                       {key: packet[key][stripe] for key in ("sub", "ins")}, spans, lengths)
        score_name = tag(step, "score", rank)
        box.send(score_name, scores=plain(scores))
        cotangent = box.receive(tag(step, "cotangent"), SCORE_KEYS)["scores"]
        box.delete(score_name)
        grads = differentiate(scores, leaves, torch.from_numpy(cotangent[stripe]))
        previous = tag(step, "vjp", rank)
        box.send(previous,
                 sub=plain(grads[0] if grads[0] is not None else torch.zeros_like(leaves[0])),
                 ins=plain(grads[1] if grads[1] is not None else torch.zeros_like(leaves[1])),
                 unused=np.array([value is None for value in grads], dtype=np.uint8))
    box.receive("finished", ACK_KEYS)
    if previous is not None:
        box.delete(previous)
    print("GOTHIC_RANK_COMPLETE", rank, start, end, box.timing, flush=True)
