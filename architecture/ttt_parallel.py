# parallel training of TTT-E2E (V6, not in the handoff): like ttt_one_step, but chunk t is scored with W_0 minus the sum of the
# TTT steps of all the chunks s <= t - source_offset (default 1: all the chunks before it, like at test time), every step taken
# at W_0. this is test-time TTT with every inner gradient taken at W_0 instead of at the weights after the steps before it
# (the first-order linearization of the inner loop), so a chunk sees as many accumulated updates as at test time, but all the
# chunks still go at once. test-time TTT is the same as TTTE2E.
# - first_order: the outer gradient treats the steps as constants, else it goes through them (gradients of gradients)
# with the steps low-rank (see ttt_one_step), the sum over the earlier chunks is a causal linear attention over their tokens:
# x_t @ (W_0 - sum_s lr_s D_s^T X_s)^T = x_t @ W_0^T - sum_s (x_t @ X_s^T) @ (lr_s D_s)
import torch
from torch.nn import functional as F
from .ttt_one_step import TTTOneStep


class TTTParallel(TTTOneStep):
    def __init__(self, config):
        super().__init__(config)
        self.source_offset = config.source_offset if config.source_offset is not None else 1
        assert self.source_offset >= 1

    def train_loss(self, idx, targets):
        logits = self.parallel_logits(idx, targets)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    def parallel_logits(self, idx, targets):
        # (B, T, V): every chunk scored with W_0 - the steps of the chunks before it, all taken at W_0 (the parallel rule).
        # also usable as a test-time rule (eval_checkpoint.py --test_rule parallel), like the fast weight layers of Clark et al.
        B, T = idx.shape
        b = self.ttt_batch_size
        n = T // b
        x_ttt, factors = self.chunk_gradients(idx, targets)
        # clip like ttt_step, every chunk's step on its own (see ttt_one_step)
        chunks = lambda t: t.view(B, n, b, t.shape[-1])
        sq = sum(((chunks(d) @ chunks(d).transpose(-1, -2)) * (chunks(x) @ chunks(x).transpose(-1, -2))).sum((-1, -2))
                 for fs in factors for d, x in fs) # (B, n)
        lr = (self.ttt_lr / torch.sqrt(sq).clamp(min=1)).repeat_interleave(b, dim=1).view(B, T, 1) # (B, T, 1) per token
        factors = [[(self.source_steps(lr * d), self.source_steps(x)) for d, x in fs] for fs in factors]
        # token i sees the steps of the tokens j of the chunks up to source_offset before its own
        chunk = torch.arange(T, device=idx.device) // b
        mask = (chunk[None, :] <= chunk[:, None] - self.source_offset).to(x_ttt.dtype) # (T, T)
        x = x_ttt
        for block, fs in zip(self.blocks[self.ttt_start:], factors):
            x = x + block.sa_heads(block.sa_norm(x))[0]
            x = x + self.accumulated_mlp(block.ff_layer, block.ff_norm(x), fs, mask)
        return self.lm_head(x)

    def accumulated_mlp(self, mlp, u, factors, mask):
        # the MLP on u (B, T, C), every token with W_0 - sum of the steps it sees (mask). factors: (lr D, X) (B, T, .)
        def linear(x, w, d, xs):
            return x @ w.T - ((x @ xs.transpose(-1, -2)) * mask) @ d
        (d1, x1), (d2, x2), (d3, x3) = factors
        a = mlp.silu(linear(u, mlp.lin_1.weight, d1, x1)) * linear(u, mlp.lin_2.weight, d2, x2)
        return linear(a, mlp.lin_3.weight, d3, x3)

    def source_steps(self, steps):
        # (B, T, .) per token: nothing to shift here, the mask picks the chunks (the controls override this)
        return steps
