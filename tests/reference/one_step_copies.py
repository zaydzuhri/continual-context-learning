# the first implementation of architecture/ttt_one_step.py, kept as the reference it's checked against (tests/check_variants.py):
# every chunk gets its own copy of the fast weights (B*n copies, 16 GB at batch 32), instead of the low-rank steps.
#
# one-step training of TTT-E2E (V4 first-order, V3 exact with first_order=False; see docs/HANDOFF_ONE_STEP.md).
# test-time TTT is the same as TTTE2E. in training every chunk t is scored with W_0 - lr * (TTT step on chunk s = t - source_offset
# of the same sequence), instead of with the W that TTT has after going through all the chunks before t. no chunk has to wait
# for the others, so they all go at once. by default s is the most recent chunk that the attention of t can't see directly
# (t - ceil(window / b) - 1; through the stacked layers it can still see further back)
# - first_order: the outer gradient treats the TTT step as a constant (V4), else it goes through it (V3, gradients of gradients)
import torch
from torch.nn import functional as F
from architecture.layers import apply_rotary_emb
from architecture.ttt_e2e import TTTE2E


def context_attention(attn, x, context, b):
    # the attention of attn (a layers.Attention) on the whole sequence x (B, T, C), where every chunk of b tokens sees its own
    # keys and values from this pass, and those of the other chunks from context (k, v) (B, H, T, C/H), a pass where they were
    # computed with W_0. the values are the same as normal attention (here everything is at W_0), only the gradients differ:
    # the loss of a chunk doesn't depend on the weights of the other chunks, like the kv cache in TTTE2E.ttt_step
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


class TTTOneStepCopies(TTTE2E):
    def __init__(self, config):
        super().__init__(config)
        assert config.seq_len % config.ttt_batch_size == 0
        b = config.ttt_batch_size
        self.source_offset = config.source_offset if config.source_offset is not None else -(-config.window_size // b) + 1
        assert self.source_offset >= 1 # (0 would be the chunk itself, then TTT would have trained on the targets it's scored on)
        self.first_order = config.first_order

    def chunk_blocks(self, x, fast_weights, context=None):
        # the TTT blocks on x (B, T, C), the input of the first one, where every chunk of b tokens has its own copy of the fast
        # weights: (B*n, out, in), chunk c of sequence j is row j*n + c. context: see context_attention, None = normal attention
        B, T, C = x.shape
        b = self.ttt_batch_size
        for i, block in enumerate(self.blocks[self.ttt_start:]):
            h = block.sa_norm(x)
            x = x + (block.sa_heads(h)[0] if context is None else context_attention(block.sa_heads, h, context[i], b))
            h = block.ff_norm(x).reshape(-1, b, C) # (B*n, b, C) every chunk is its own row, with its own weights
            x = x + block.ff_layer(h, fast_weights[i]).reshape(B, T, C)
        return self.lm_head(x) # (B, T, V)

    def chunk_gradients(self, idx, targets):
        # the TTT gradient of every chunk at W_0, all at once. returns x_ttt (the input of the first TTT block), W (the copies of
        # W_0, one per chunk: (B*n, out, in)) and the gradient of the loss of every chunk on its copy (same shapes as W)
        B, T = idx.shape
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
        # 2. every chunk gets its own copy of W_0 to take the gradient on
        W = self.init_fast_weights(B * (T // b))
        logits = self.chunk_blocks(x_ttt, W, context)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').view(-1, b).mean(dim=1) # (B*n,) loss per chunk
        # create_graph: keep the graph of the gradient, so the outer gradient can go through the TTT step (gradients of gradients)
        # retain_graph: the graph of step 1 is still needed by the outer backward
        grads = torch.autograd.grad(loss.sum(), [w for ws in W for w in ws], create_graph=not self.first_order, retain_graph=True)
        return x_ttt, W, grads

    def train_loss(self, idx, targets):
        B, T = idx.shape
        n = T // self.ttt_batch_size # chunks per sequence
        x_ttt, W, grads = self.chunk_gradients(idx, targets)
        # clip like ttt_step, every chunk on its own
        norm = torch.sqrt(sum(torch.linalg.vector_norm(g, dim=(1, 2))**2 for g in grads)) # (B*n,)
        lr = (self.ttt_lr / norm.clamp(min=1)).view(-1, 1, 1)
        steps = [self.source_steps((lr * g).view(B, n, *g.shape[1:])).reshape(B * n, *g.shape[1:]) for g in grads]
        del grads # (big: one copy of the weights per chunk, so free it as soon as possible)
        # 3. score every chunk with its one-step weights, all at once (the attention between the chunks is normal here)
        W = [[w - s for w, s in zip(ws, steps[3*j:3*j+3])] for j, ws in enumerate(W)]
        del steps
        logits = self.chunk_blocks(x_ttt, W)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))

    def source_steps(self, steps):
        # steps: (B, n, out, in), the TTT step of every chunk. chunk t gets the step of chunk t - source_offset,
        # the first source_offset chunks have no source and get no step (they are scored with W_0)
        o = self.source_offset
        return torch.cat((torch.zeros_like(steps[:, :o]), steps[:, :-o]), dim=1)


class TTTOneStepCopiesOtherSeq(TTTOneStepCopies):
    # control C4 (ttt_one_step_other_seq), with copies
    def source_steps(self, steps):
        B = steps.shape[0]
        return super().source_steps(steps[(torch.arange(B, device=steps.device) + 1) % B])
