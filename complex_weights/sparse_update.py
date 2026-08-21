# sparse_update.py — restrict how many "neurons" change per batch.
#
# Philosophy (tasks.md extension): the minimum change to the network per batch
# that moves it closest to the goal. Instead of updating all parameters every
# batch, only k neurons change; the rest are held. Slowly, structurally.
#
# Neuron = one conv OUTPUT channel (its filter weights + bias). Enumerated flat
# across all Conv2d (and PhaseConv2d) layers so batch t touches k of N neurons.
#
# Selection policy (a hyperparameter):
#   'roundrobin' — cycle neuron (t..t+k) mod N. Deterministic slow drip.
#   'gradnorm'   — greedy: the k neurons with largest gradient norm this batch
#                  (max loss-drop per unit change). The "closest to core" rule.
#   'random'     — k neurons drawn uniformly at random each batch (control).
#   'sampgreedy' — hybrid: sample a random pool of `pool` candidates, then pick
#                  the greedy top-k by grad norm WITHIN that pool. pool=k -> pure
#                  random; pool=N -> pure gradnorm. Random pool gives coverage
#                  (de-starves greedy); greedy-in-pool keeps exploitation.
#
# Mechanism is optimizer-agnostic and EXACT: snapshot params, let the optimizer
# step normally, then revert every UNSELECTED channel to its pre-step value.
# Only the selected neurons actually moved.
import torch
import torch.nn as nn


def _conv_types():
    from phaseconv import PhaseConv2d
    return (nn.Conv2d, PhaseConv2d)


class SparseNeuronUpdater:
    def __init__(self, model, k=1, policy="roundrobin", pool=0):
        self.k, self.policy, self.t = max(1, int(k)), policy, 0
        # sampgreedy candidate-pool size; default 3k. Clamped to [k, N] in select.
        self.pool = int(pool) if pool else 3 * self.k
        self.neurons = []          # each: list of (param_tensor, channel_index)
        seen = {}
        self.params = []           # unique param tensors (for cheap snapshot)
        conv_types = _conv_types()
        for m in model.modules():
            if not isinstance(m, conv_types):
                continue
            wt = m.weight if hasattr(m, "weight") else m.theta  # PhaseConv uses theta
            n_out = wt.shape[0]
            bias = getattr(m, "bias", None)
            for oc in range(n_out):
                sl = [(wt, oc)]
                if bias is not None:
                    sl.append((bias, oc))
                self.neurons.append(sl)
            for p in ([wt] + ([bias] if bias is not None else [])):
                if id(p) not in seen:
                    seen[id(p)] = True
                    self.params.append(p)
        self.N = len(self.neurons)
        if self.N == 0:
            raise ValueError("SparseNeuronUpdater found no conv neurons")

    def _grad_norm(self, sl):
        tot = 0.0
        for p, oc in sl:
            if p.grad is not None:
                tot += p.grad[oc].pow(2).sum().item()
        return tot

    def select(self):
        """Return indices of the k neurons allowed to change this batch.
        gradnorm requires gradients to already exist (call after backward)."""
        if self.policy == "roundrobin":
            sel = [(self.t + j) % self.N for j in range(self.k)]
            self.t += self.k
            return sel
        if self.policy == "random":
            return torch.randperm(self.N)[:self.k].tolist()
        if self.policy == "gradnorm":
            cand = range(self.N)
            return self._greedy_topk(cand)
        if self.policy == "sampgreedy":
            m = min(self.N, max(self.k, self.pool))
            cand = torch.randperm(self.N)[:m].tolist()
            return self._greedy_topk(cand)
        raise ValueError(f"unknown policy {self.policy}")

    def _greedy_topk(self, cand):
        """Top-k of candidate indices by grad norm (needs grads present)."""
        ranked = sorted(((self._grad_norm(self.neurons[i]), i) for i in cand),
                        reverse=True)
        return [i for _, i in ranked[:self.k]]

    @torch.no_grad()
    def snapshot(self):
        return {id(p): p.detach().clone() for p in self.params}

    @torch.no_grad()
    def revert(self, snap, sel):
        """Restore every UNSELECTED channel to its pre-step value."""
        keep = set(sel)
        for i, sl in enumerate(self.neurons):
            if i in keep:
                continue
            for p, oc in sl:
                p.data[oc].copy_(snap[id(p)][oc])

    def step(self, optimizer):
        """Call AFTER loss.backward(): selects, steps, reverts unselected.
        Returns the selected neuron indices (for logging)."""
        sel = self.select()          # gradnorm needs grads (present post-backward)
        snap = self.snapshot()       # pre-step values
        optimizer.step()
        self.revert(snap, sel)
        return sel
