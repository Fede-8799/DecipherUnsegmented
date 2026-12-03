"""Training-only blend: favor spans with a stronger upper tail of lexical matches."""
import os
import math

import torch


def span_potential(native, lexical, viable, alpha):
    if alpha == 0:
        return native
    if not 0 < alpha <= 1:
        raise ValueError("invalid span mixture")
    # All scores include the original lexical prior. Reweight the viable span
    # with the average of its ten strongest stem likelihoods, in log space.
    # The native dynamic program still marginalizes full, non-overlapping paths.
    k = min(10, lexical.size('vocab'))
    top = lexical.rename(None).topk(k, dim=-1).values
    boosted = top.logsumexp(dim=-1) - math.log(k) + math.log(lexical.size('vocab'))
    delta = boosted - native.rename(None)
    modified = native.rename(None) + alpha * delta
    return torch.where(viable.rename(None), modified, native.rename(None)).rename(*native.names)


_reported = False


def apply_span_objective(native, lexical, viable):
    alpha = float(os.environ.get("GOTHIC_SPAN_PILOT_ALPHA", "0"))
    if alpha == 0:
        return native
    potential = span_potential(native, lexical, viable, alpha)
    global _reported
    if not _reported and torch.is_grad_enabled():
        assert potential.requires_grad and lexical.requires_grad
        with torch.no_grad():
            assert (potential.rename(None) != native.rename(None)).any()
        def gate(grad):
            global _reported
            plain = grad.rename(None)
            if not torch.isfinite(plain).all() or not (plain != 0).any():
                raise RuntimeError("Span potential did not receive finite nonzero gradient")
            _reported = True
            print("SPAN_GRADIENT_GATE_PASS", float(plain.abs().max()), flush=True)
        potential.register_hook(gate)
    return potential


def install(path):
    source = path.read_text()
    marker = "        if g.span_candidates == 'oracle_word':\n            bs = span_log_probs.size('batch')"
    assert source.count(marker) == 1
    patch = """        if self.training:
            from gothic_span_objective import apply_span_objective
            span_log_probs = apply_span_objective(
                span_log_probs, matches.ll, extracted.viable_spans.viable)

"""
    path.write_text(source.replace(marker, patch + marker))


def self_test():
    lexical = torch.arange(48, dtype=torch.float32).reshape(1, 2, 2, 12).requires_grad_()
    lexical = lexical.refine_names('batch', 'len_s', 'len_e', 'vocab')
    native = lexical.logsumexp(dim='vocab')
    mask = torch.tensor([[[True, True], [True, False]]]).refine_names(*native.names)
    assert span_potential(native, lexical, mask, 0) is native
    variant = span_potential(native, lexical, mask, 0.35)
    assert torch.equal(variant.rename(None)[~mask.rename(None)], native.rename(None)[~mask.rename(None)])
    gr0, = torch.autograd.grad(native.rename(None).sum(), lexical, retain_graph=True)
    gr1, = torch.autograd.grad(variant.rename(None).sum(), lexical)
    assert torch.isfinite(gr1).all() and not torch.equal(gr0, gr1)
    print("SPAN_SYNTHETIC_GATE_PASS", flush=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    self_test()
    if len(sys.argv) == 2:
        install(Path(sys.argv[1]))
