# parallel training of TTT-E2E with the outer gradient exact through the most recent steps (V8, not in the handoff): like
# ttt_parallel, chunk t is scored with W_0 minus the sum of the TTT steps of all the chunks before it, all taken at W_0. the
# outer gradient goes through the steps of the meta_steps chunks just before t (exact, gradients of gradients), and treats
# the older steps as constants (first-order):
#   W^(t) = W_0 - sum_{t - meta_steps <= s < t} step_s(W_0) - sg( sum_{s < t - meta_steps} step_s(W_0) )
# meta_steps = 0 is ttt_parallel (first-order), meta_steps >= n - 1 is ttt_parallel --exact. the idea: the exact gradient
# through a step teaches the model what to store (one-step exact, V3, recalls better than V4), while with all the steps
# exact (ttt_parallel --exact) the model games the proxy (an update summed 15 times at W_0 that the real trajectory doesn't
# give). the loss is the same as ttt_parallel's, only the gradient differs. test-time TTT is the same as TTTE2E
import torch
from torch.nn import functional as F
from .ttt_parallel import TTTParallel


class TTTParallelMixed(TTTParallel):
    def __init__(self, config):
        super().__init__(config)
        assert self.source_offset == 1
        self.exact_steps = config.meta_steps
        self.first_order = False # (chunk_gradients keeps the graph of the steps, the old ones are detached below)

    def train_loss(self, idx, targets):
        B, T = idx.shape
        b = self.ttt_batch_size
        n = T // b
        x_ttt, factors = self.chunk_gradients(idx, targets)
        # clip like ttt_step, every chunk's step on its own (see ttt_one_step)
        chunks = lambda t: t.view(B, n, b, t.shape[-1])
        sq = sum(((chunks(d) @ chunks(d).transpose(-1, -2)) * (chunks(x) @ chunks(x).transpose(-1, -2))).sum((-1, -2))
                 for fs in factors for d, x in fs) # (B, n)
        lr = (self.ttt_lr / torch.sqrt(sq).clamp(min=1)).repeat_interleave(b, dim=1).view(B, T, 1) # (B, T, 1) per token
        factors = [[(self.source_steps(lr * d), self.source_steps(x)) for d, x in fs] for fs in factors] # (the control swaps them)
        # token i sees the steps of the tokens j of the chunks before its own: exactly the meta_steps most recent ones,
        # as constants the older ones
        chunk = torch.arange(T, device=idx.device) // b
        dist = chunk[:, None] - chunk[None, :] # (T, T) how many chunks j is before i
        recent = ((dist >= 1) & (dist <= self.exact_steps)).to(x_ttt.dtype)
        old = (dist > self.exact_steps).to(x_ttt.dtype)
        x = x_ttt
        for block, fs in zip(self.blocks[self.ttt_start:], factors):
            x = x + block.sa_heads(block.sa_norm(x))[0]
            x = x + self.mixed_mlp(block.ff_layer, block.ff_norm(x), fs, recent, old)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))

    def mixed_mlp(self, mlp, u, factors, recent, old):
        # the MLP on u (B, T, C), every token with W_0 - the steps it sees, through the recent ones, constant the old ones
        def linear(x, w, d, xs):
            return (x @ w.T - ((x @ xs.transpose(-1, -2)) * recent) @ d
                    - ((x @ xs.detach().transpose(-1, -2)) * old) @ d.detach())
        (d1, x1), (d2, x2), (d3, x3) = factors
        a = mlp.silu(linear(u, mlp.lin_1.weight, d1, x1)) * linear(u, mlp.lin_2.weight, d2, x2)
        return linear(a, mlp.lin_3.weight, d3, x3)
