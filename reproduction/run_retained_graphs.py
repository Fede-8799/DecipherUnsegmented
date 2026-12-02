"""Opt-in retained-graph trainer; preserves the pinned model and checkpoint identity."""
import resource
import torch

from mit2019.training import FlowTraining
from mit2019.objective import flow_objective

LIMIT_KIB = 12 * 1024 * 1024

def retained(self, columns, flow):
    blocks = []
    for part in self._score_blocks():
        blocks.append(part)
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > LIMIT_KIB:
            raise RuntimeError("Retained-graph memory guard exceeded 12 GiB")
    logs = torch.cat([p.log_probs.detach() for p in blocks]).requires_grad_()
    alignment = torch.cat([p.source_penalties.detach() for p in blocks]).sum().requires_grad_()
    loss, nll, reg = flow_objective(logs[:, columns], flow.to(logs), alignment)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite objective")
    score_gradient, penalty_gradient = torch.autograd.grad(loss, (logs, alignment))
    offset = 0
    for part in blocks:
        end = offset + len(part.log_probs)
        torch.autograd.backward((part.log_probs, part.source_penalties.sum()),
                                (score_gradient[offset:end], penalty_gradient))
        offset = end
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > LIMIT_KIB:
        raise RuntimeError("Retained-graph memory guard exceeded 12 GiB")
    return loss, nll, reg

def install():
    FlowTraining._differentiate_objective = retained

if __name__ == "__main__":
    from mit2019.run import main
    install()
    print("RETAINED_GRAPHS_ENABLED guard=12GiB", flush=True)
    main()
