# picard training of TTT-E2E (V7, not in the handoff): ttt_parallel takes the TTT step of every chunk at W_0, so chunk t is scored
# with W_0 - sum_{s<t} lr_s grad l_s(W_0), not with the weights of test-time TTT, where every step is taken at the weights after
# the steps before it. here that is fixed by picard (fixed-point) iterations, every one of them parallel over the chunks:
#   iteration k takes the step of every chunk s at the weights the iteration before gave it,
#   W_{s-1}^(k-1) = W_0 - sum_{r<s} step_r^(k-1), with step^(0) = 0 (all at W_0),
#   step_s^(k) = lr_s grad l_s(W_{s-1}^(k-1))   (lr_s with the clipping of ttt_step)
# and in the end every chunk t is scored with W_0 - sum_{s<t} step_s^(K). K = 1 is ttt_parallel. every iteration makes one more
# chunk exact (chunk 1 always is, its weights are W_0), so with K = n - 1 (n chunks) the weights are those of test-time TTT:
# the loss is the TTT-E2E loss, and its gradient is the one of ttt_truncated meta_steps=1 (first-order) or of TTT-E2E (exact).
# a step is taken like in ttt_step: the keys and values of the other chunks are constants for it (the kv cache), from a pass
# where every chunk has its own weights of the iteration before (= what the kv cache would have held at test time).
# test-time TTT is the same as TTTE2E.
# - picard_iters: K
# - first_order: the outer gradient treats the steps as constants (the iterations then run without a graph), else it goes
#   through all the iterations (gradients of gradients)
# the steps are low-rank, every matrix's step of chunk s is (lr_s D_s)^T X_s (see ttt_one_step), and the sum over the chunks
# before a token is a causal linear attention over their tokens (see ttt_parallel)
import contextlib
import torch
from torch.nn import functional as F
from .ttt_one_step import context_attention
from .ttt_parallel import TTTParallel


class TTTPicard(TTTParallel):
    def __init__(self, config):
        super().__init__(config)
        self.picard_iters = config.picard_iters

    def train_loss(self, idx, targets):
        B, T = idx.shape
        x = self.token_embedding_table(idx)
        for block in self.blocks[:self.ttt_start]: # the blocks before the TTT blocks don't depend on the fast weights
            x = block(x)[0]
        x_ttt = x
        # token i sees the steps of the tokens j of the chunks up to source_offset before its own (default 1: all earlier ones)
        chunk = torch.arange(T, device=idx.device) // self.ttt_batch_size
        mask = (chunk[None, :] <= chunk[:, None] - self.source_offset).to(x_ttt.dtype) # (T, T)
        steps = None # no steps yet: every chunk at W_0
        for _ in range(self.picard_iters):
            steps = self.picard_step(x_ttt, targets, steps, mask)
        if steps is not None:
            steps = [[(self.source_steps(d), self.source_steps(x)) for d, x in fs] for fs in steps] # (the control swaps them)
        x = self.ttt_blocks(x_ttt, steps, mask)[0]
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))

    def picard_step(self, x_ttt, targets, steps, mask, first_order=None):
        # one picard iteration: the TTT step of every chunk at the weights that steps give it, all at once.
        # returns per TTT block the (lr D, X) of its 3 matrices, (B, T, out) and (B, T, in)
        B, T, _ = x_ttt.shape
        b = self.ttt_batch_size
        n = T // b
        first_order = self.first_order if first_order is None else first_order
        if first_order: # the steps will be constants: nothing here needs a graph for the outer gradient
            x_ttt = x_ttt.detach()
        # 1. the keys and values of every chunk, at its own weights
        with torch.no_grad() if first_order else contextlib.nullcontext():
            context = self.ttt_blocks(x_ttt, steps, mask)[1]
        # 2. the gradient of every chunk's loss at the outputs of the MLPs' matrices, every chunk seeing the others through context
        x, _, inputs, outputs = self.ttt_blocks(x_ttt, steps, mask, context)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').view(-1, b).mean(dim=1) # (B*n,) loss per chunk
        grads = torch.autograd.grad(loss.sum(), [h for hs in outputs for h in hs], create_graph=not first_order)
        factors = [(d, x.detach() if first_order else x) for d, x in zip(grads, [x for xs in inputs for x in xs])]
        # clip like ttt_step, every chunk's step on its own: |D^T X|^2 = sum((D D^T) * (X X^T))
        chunks = lambda t: t.view(B, n, b, t.shape[-1])
        sq = sum(((chunks(d) @ chunks(d).transpose(-1, -2)) * (chunks(x) @ chunks(x).transpose(-1, -2))).sum((-1, -2))
                 for d, x in factors) # (B, n)
        lr = (self.ttt_lr / torch.sqrt(sq).clamp(min=1)).repeat_interleave(b, dim=1).view(B, T, 1) # (B, T, 1) per token
        return [[(lr * d, x) for d, x in factors[3*j:3*j+3]] for j in range(len(outputs))]

    def ttt_blocks(self, x, steps, mask, context=None):
        # the TTT blocks on x (B, T, C), every token's MLPs at W_0 minus the steps it sees (mask). steps: per TTT block the
        # (lr D, X) of its 3 matrices, or None (all at W_0). with context (the keys and values of every TTT block, from another
        # pass) the attention is context_attention: a chunk sees the other chunks only through context, so the gradient of its
        # loss stays in its own tokens. returns the output, the keys and values, and the inputs and outputs of the matrices
        kvs, inputs, outputs = [], [], []
        for i, block in enumerate(self.blocks[self.ttt_start:]):
            if context is None:
                h, kv = block.sa_heads(block.sa_norm(x))
            else:
                h, kv = context_attention(block.sa_heads, block.sa_norm(x), context[i], self.ttt_batch_size), None
            x = x + h
            u = block.ff_norm(x)
            mlp = block.ff_layer
            s1, s2, s3 = steps[i] if steps is not None else (None, None, None)
            h1, h2 = self.linear(u, mlp.lin_1.weight, s1, mask), self.linear(u, mlp.lin_2.weight, s2, mask)
            a = mlp.silu(h1) * h2
            out = self.linear(a, mlp.lin_3.weight, s3, mask)
            x = x + out
            kvs.append(kv)
            inputs.append((u, u, a))
            outputs.append((h1, h2, out))
        return x, kvs, inputs, outputs

    @staticmethod
    def linear(x, w, step, mask):
        # x @ (W_0 - sum of the steps that every token sees)^T, step = (lr D, X) (B, T, .) or None
        out = x @ w.T
        if step is not None:
            d, xs = step
            out = out - ((x @ xs.transpose(-1, -2)) * mask) @ d
        return out

    def source_steps(self, steps):
        # (B, T, .) per token: the steps that the final scoring uses (the control overrides this)
        return steps
