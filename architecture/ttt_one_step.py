# one-step training of TTT-E2E (V4 first-order, V3 exact with first_order=False; see docs/HANDOFF_ONE_STEP.md).
# test-time TTT is the same as TTTE2E. in training every chunk t is scored with W_0 - lr * (TTT step on chunk s = t - source_offset
# of the same sequence), instead of with the W that TTT has after going through all the chunks before t. no chunk has to wait
# for the others, so they all go at once. by default s is the most recent chunk that the attention of t can't see directly
# (t - ceil(window / b) - 1; through the stacked layers it can still see further back)
# - first_order: the outer gradient treats the TTT step as a constant (V4), else it goes through it (V3, gradients of gradients)
#
# the steps are kept low-rank instead of as one copy of the weights per chunk: the gradient of a chunk's loss for an MLP matrix
# W (out, in) is a sum over its b tokens of outer products, G = D^T X, with D (b, out) the gradient at the matrix's output and
# X (b, in) its input. so the chunk scored with W_0 - lr G computes x @ W_0^T - lr (x @ X^T) @ D, through (b, b) matrices.
# the values and gradients are the same as with copies (tests/reference/one_step_copies.py), at a fraction of the memory
import torch
from torch.nn import functional as F
from .layers import apply_rotary_emb
from .ttt_e2e import TTTE2E


def context_attention(attn, x, context, b):
    # the attention of attn (a layers.Attention) on the whole sequence x (B, T, C), where every chunk of b tokens sees its own
    # keys and values from this pass, and those of the other chunks from context (k, v) (B, H, T, C/H), a pass where they were
    # computed with W_0. the values are the same as normal attention (here everything is at W_0), only the gradients differ:
    # the loss of a chunk doesn't depend on the tokens of the other chunks in this pass, like the kv cache in TTTE2E.ttt_step
    B, T, C = x.shape
    H, D = attn.head_num, attn.head_size
    q = attn.query(x).view(B, T, H, D).transpose(1, 2) # (B, H, T, C/H)
    k = attn.key(x).view(B, T, H, D).transpose(1, 2)
    v = attn.value(x).view(B, T, H, D).transpose(1, 2)
    k_ctx, v_ctx = context
    _, k_ctx = apply_rotary_emb(q, k_ctx, attn.angles[:T])
    q, k = apply_rotary_emb(q, k, attn.angles[:T])
    chunk = torch.arange(T, device=x.device) // b
    same = chunk[:, None] == chunk[None, :] # (T, T) True where the query and the key are in the same chunk
    wei = torch.where(same, q @ k.transpose(-2, -1), q @ k_ctx.transpose(-2, -1)) * D ** -0.5
    wei = wei.masked_fill(attn.window[:T, :T] == 0, float('-inf'))
    wei = F.softmax(wei, dim=-1)
    out = (wei * same) @ v + (wei * ~same) @ v_ctx # (B, H, T, C/H)
    return attn.o(out.transpose(1, 2).contiguous().view(B, T, C))


class TTTOneStep(TTTE2E):
    exact_keys = False # (ttt_parallel_keys: first-order, but the outer gradient goes through the inputs X of the steps)

    def __init__(self, config):
        super().__init__(config)
        assert config.seq_len % config.ttt_batch_size == 0
        b = config.ttt_batch_size
        self.source_offset = config.source_offset if config.source_offset is not None else -(-config.window_size // b) + 1
        assert self.source_offset >= 1 # (0 would be the chunk itself, then TTT would have trained on the targets it's scored on)
        self.first_order = config.first_order

    def chunk_gradients(self, idx, targets):
        # the TTT gradient of every chunk at W_0, all at once, as low-rank factors. returns x_ttt (the input of the first TTT
        # block) and for every TTT block the factors (D, X) of its 3 matrices: (B, T, out) and (B, T, in), the gradient of
        # chunk c is D_c^T X_c with D_c, X_c the rows of the chunk's tokens
        b = self.ttt_batch_size
        # 1. a normal pass at W_0: the input of the TTT blocks (the blocks before them don't depend on the fast weights, so this
        # is shared by all the passes after it) and the keys and values that the chunks see from each other in the TTT blocks
        x = self.token_embedding_table(idx)
        context = []
        for i, block in enumerate(self.blocks):
            if i == self.ttt_start:
                x_ttt = x
            x, kv = block(x)
            context.append(kv)
        context = context[self.ttt_start:]
        # 2. the TTT blocks again, every chunk seeing the others through the context, with the MLPs written out so the gradients
        # at the outputs of their matrices can be taken. the gradient of the sum of the chunks' losses there is, at every token,
        # the gradient of its own chunk's loss (the other chunks don't see this pass)
        x = x_ttt
        inputs, outputs = [], []
        for i, block in enumerate(self.blocks[self.ttt_start:]):
            x = x + context_attention(block.sa_heads, block.sa_norm(x), context[i], b)
            u = block.ff_norm(x)
            mlp = block.ff_layer
            h1, h2 = u @ mlp.lin_1.weight.T, u @ mlp.lin_2.weight.T
            a = mlp.silu(h1) * h2
            out = a @ mlp.lin_3.weight.T
            x = x + out
            inputs.append((u, u, a))
            outputs.append((h1, h2, out))
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').view(-1, b).mean(dim=1) # (B*n,) loss per chunk
        # create_graph: keep the graph of the gradient, so the outer gradient can go through the TTT step (gradients of gradients)
        # retain_graph: the graph of step 1 is still needed by the outer backward
        grads = torch.autograd.grad(loss.sum(), [h for hs in outputs for h in hs], create_graph=not self.first_order, retain_graph=True)
        factors = []
        for j, xs in enumerate(inputs):
            # first-order: the step is a constant for the outer gradient, so its inputs are too (unless exact_keys)
            factors.append([(d, x.detach() if self.first_order and not self.exact_keys else x)
                            for d, x in zip(grads[3*j:3*j+3], xs)])
        return x_ttt, factors

    def train_loss(self, idx, targets):
        B, T = idx.shape
        b = self.ttt_batch_size
        n = T // b # chunks per sequence
        x_ttt, factors = self.chunk_gradients(idx, targets)
        chunks = lambda t: t.view(B, n, b, t.shape[-1]) # (B, n, b, .)
        factors = [[(chunks(d), chunks(x)) for d, x in fs] for fs in factors]
        # clip like ttt_step, every chunk on its own: |D^T X|^2 = sum((D D^T) * (X X^T)) for the norm of each matrix's step
        sq = sum(((d @ d.transpose(-1, -2)) * (x @ x.transpose(-1, -2))).sum((-1, -2)) for fs in factors for d, x in fs) # (B, n)
        lr = (self.ttt_lr / torch.sqrt(sq).clamp(min=1)).view(B, n, 1, 1)
        # chunk t gets the step of chunk t - source_offset
        factors = [[(self.source_steps(lr * d), self.source_steps(x)) for d, x in fs] for fs in factors]
        # 3. score every chunk with its one-step weights, all at once (the attention between the chunks is normal here)
        x = x_ttt
        for block, fs in zip(self.blocks[self.ttt_start:], factors):
            x = x + block.sa_heads(block.sa_norm(x))[0]
            x = x + self.stepped_mlp(block.ff_layer, block.ff_norm(x), fs)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))

    def stepped_mlp(self, mlp, u, factors):
        # the MLP on u (B, T, C), every chunk with W_0 - (lr D)^T X of its source chunk. factors: (lr D, X) of the 3 matrices,
        # (B, n, b, .)
        B, T, C = u.shape
        b = self.ttt_batch_size
        def linear(x, w, d, xs):
            # x @ (W_0 - d^T xs)^T, every chunk with its own d, xs
            return x @ w.T - ((x.view(B, T // b, b, -1) @ xs.transpose(-1, -2)) @ d).view(B, T, -1)
        (d1, x1), (d2, x2), (d3, x3) = factors
        a = mlp.silu(linear(u, mlp.lin_1.weight, d1, x1)) * linear(u, mlp.lin_2.weight, d2, x2)
        return linear(a, mlp.lin_3.weight, d3, x3)

    def source_steps(self, steps):
        # steps: (B, n, ...), something of every chunk's step. chunk t gets the one of chunk t - source_offset,
        # the first source_offset chunks have no source and get zeros (no step: they are scored with W_0)
        o = self.source_offset
        return torch.cat((torch.zeros_like(steps[:, :o]), steps[:, :-o]), dim=1)
