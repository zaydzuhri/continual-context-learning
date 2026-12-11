# the language model of in-batch learning: architecture/layers.py's LM (full attention), with the MLPs of the top
# `plastic_blocks` blocks (with plastic_attention also their attention projections query, key, value, o) written out so that
# - pass 1 can record the inputs and outputs of every plastic matrix (to get the per-sequence gradients, see objective.py)
# - pass 2 can run them with weights given from outside: one set per sequence, or one per group of consecutive sequences
# plus eta: the consolidation step size, one learned positive scalar per plastic matrix (eta = exp(log_eta))
# speed (the same math as before):
# - attention with torch's scaled_dot_product_attention, which uses flash attention when it can (bf16 or fp16 on an
#   Ampere or newer GPU). exact mode needs gradients of gradients, which flash attention doesn't have, so the plastic
#   blocks then use the plain (math) attention kernel
# - compile_parts(): torch.compile of the parts of the forward that don't contain a plastic matrix
import math
import contextlib
from typing import NamedTuple
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from architecture.layers import LM

# the plastic matrices of a block, (module, name): the MLP's, and with plastic_attention first the attention projections
MLP_MATRICES = (('ff_layer', 'lin_1'), ('ff_layer', 'lin_2'), ('ff_layer', 'lin_3'))
ATTENTION_MATRICES = (('sa_heads', 'query'), ('sa_heads', 'key'), ('sa_heads', 'value'), ('sa_heads', 'o'))


class Step(NamedTuple):
    """ the weights after a step, for window b: w - scale sum_p g_{partners[b, p]}, with g_j = D_j^T U_j window j's gradient
    (U_j: the matrix's inputs at window j's tokens, D_j: the gradients with respect to its outputs there, from pass 1).
    applied without building them: (w - scale sum_p D_p^T U_p) u = w u - scale sum_p D_p^T (U_p u), linear attention (no
    softmax) of the window's inputs u (queries) over the partner windows' tokens (keys U, values D) """
    w: torch.Tensor        # (out, in)
    keys: torch.Tensor     # (B, T, in)
    values: torch.Tensor   # (B, T, out)
    partners: torch.Tensor # (B, P) window indices
    scale: torch.Tensor    # scalar
    naive: bool = False    # all partners at once (the reference) instead of LinearAttention


class LinearAttention(torch.autograd.Function):
    """ out[b] = sum_p (q[b] k[j]^T) v[j], j = partners[b, p]: q (B, Tq, in), k (B, Tk, in), v (B, Tk, out), partners (B, P).
    one partner at a time, like flash attention: at most one (B, Tq, Tk) block of scores in memory, and none kept for the
    backward (it recomputes them). the matmuls run in the autocast dtype (bf16), the sums over partners in float32 """
    @staticmethod
    def _dtype(q):
        if q.is_cuda and torch.is_autocast_enabled('cuda'):
            return torch.get_autocast_dtype('cuda')
        return q.dtype

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, q, k, v, partners):
        dt = LinearAttention._dtype(q)
        qc, kc, vc = q.to(dt), k.to(dt), v.to(dt)
        out = torch.zeros(*q.shape[:2], v.shape[2], dtype=torch.promote_types(dt, torch.float32), device=q.device)
        for p in range(partners.shape[1]):
            j = partners[:, p]
            out += (qc @ kc[j].transpose(1, 2)) @ vc[j]
        ctx.save_for_backward(q, k, v, partners)
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, dout):
        q, k, v, partners = ctx.saved_tensors
        dt = LinearAttention._dtype(q)
        acc = torch.promote_types(dt, torch.float32)
        qc, kc, vc, dc = q.to(dt), k.to(dt), v.to(dt), dout.to(dt)
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        dq = torch.zeros(q.shape, dtype=acc, device=q.device) if need_q else None
        dk = torch.zeros(k.shape, dtype=acc, device=k.device) if need_k else None
        dv = torch.zeros(v.shape, dtype=acc, device=v.device) if need_v else None
        for p in range(partners.shape[1]):
            j = partners[:, p]
            kj, vj = kc[j], vc[j]
            dA = dc @ vj.transpose(1, 2) # (B, Tq, Tk): the gradient of the scores
            if need_q:
                dq += dA @ kj
            if need_k:
                dk.index_add_(0, j, (dA.transpose(1, 2) @ qc).to(acc))
            if need_v:
                A = qc @ kj.transpose(1, 2)
                dv.index_add_(0, j, (A.transpose(1, 2) @ dc).to(acc))
        return (dq.to(q.dtype) if need_q else None, dk.to(k.dtype) if need_k else None,
                dv.to(v.dtype) if need_v else None, None)


class GroupStep(NamedTuple):
    """ the same weights as Step, for the two steps of the objective, computed chunkwise: windows b = k G + r, in groups of
    G. across windows through the group's state S_k = sum_{j in group k} D_j^T U_j (the group's summed gradient, (out, in)),
    within a window by attention over its own tokens:
    - exclude_self (leave-one-out): (w - scale (S_k - g_b)) u = w u - scale (S_k u - sum_t D_{b,t} (U_{b,t} . u))
    - shift (the unrelated step): window b of group k gets group k-1's state, all of it """
    w: torch.Tensor      # (out, in)
    keys: torch.Tensor   # (B, T, in)
    values: torch.Tensor # (B, T, out)
    G: int
    exclude_self: bool
    shift: bool
    scale: torch.Tensor  # scalar


def group_step(u, step):
    B, T, _ = u.shape
    K = B // step.G
    k = step.keys.reshape(K, step.G * T, -1)
    v = step.values.reshape(K, step.G * T, -1)
    S = v.transpose(1, 2) @ k # (K, out, in)
    if step.shift:
        S = S.roll(1, 0)
    corr = matmul(u, S)
    if step.exclude_self:
        corr = corr - (u @ step.keys.transpose(1, 2)) @ step.values
    return u @ step.w.T - step.scale * corr


def attend(q, step):
    # sum_p (q k_p^T) v_p over the step's partner windows (see Step)
    if step.naive:
        k = step.keys[step.partners].flatten(1, 2)   # (B, P Tk, in)
        v = step.values[step.partners].flatten(1, 2) # (B, P Tk, out)
        return (q @ k.transpose(1, 2)) @ v
    return LinearAttention.apply(q, step.keys, step.values, step.partners)


def matmul(u, w):
    # u (B, T, in) times w^T. w is one of
    # - (out, in): shared by all sequences
    # - (n, out, in): one per group of B/n consecutive sequences (n = B: one per sequence)
    # - a pair (w0, dw): the weights w0 - dw, w0 (out, in) shared and dw (n, out, in). computed as u w0^T - u dw^T, so that
    #   in bf16 a small step dw isn't rounded away in w0 - dw
    # - a Step: the weights after a step, applied as linear attention
    if isinstance(w, Step):
        return u @ w.w.T - w.scale * attend(u, w)
    if isinstance(w, GroupStep):
        return group_step(u, w)
    if isinstance(w, GroupWeights):
        return GroupLinear.apply(u, w.w, w.scale, w.S, w.K, w.sink, w.m, w.f)
    if isinstance(w, GroupKV):
        return GroupKVLinear.apply(u, w.w, w.scale, w.U, w.D, w.K, w.sink, w.m, w.f)
    if isinstance(w, tuple):
        w0, dw = w[:2]
        if len(w) > 2: # (w0, dw, f): the input gradient of the step's part times f (one-pass keys option)
            return u @ w0.T - ScaledInputGrad.apply(u, dw, w[2])
        return u @ w0.T - matmul(u, dw)
    if w.dim() == 2:
        return u @ w.T
    n = w.shape[0]
    B, T, C = u.shape
    return (u.reshape(n, (B // n) * T, C) @ w.transpose(1, 2)).view(B, T, -1)


class GroupWeights(NamedTuple):
    """ one-pass in-batch learning's weights (objective.onepass_loss, stream_loss): group k of the B/K consecutive
    sequences of the batch runs with w - scale S[k] (S None: w for all). the backward pass gives every group's own weight
    gradient g_k (summed over its sequences and tokens) and writes it to sink[m]: the step for the windows that come later """
    w: torch.Tensor           # (out, in)
    scale: torch.Tensor       # scalar (eta of the matrix)
    S: torch.Tensor           # (K, out, in) float32, or None
    K: int                    # the number of groups
    sink: dict                # g_k goes to sink[m], (K, out, in)
    m: int                    # the matrix's index in the flat list of plastic matrices
    f: float = 1.0            # the step's part of the input gradient times f (2: the keys option)


class GroupLinear(torch.autograd.Function):
    """ y = u (w - scale S_k)^T for group k (see GroupWeights), with one matmul per group. the backward pass computes every
    group's weight gradient g_k once and uses it three times: the gradient of w is their sum, the gradient of scale is
    -sum_k <S_k, g_k>, and g_k itself is the group's step for later windows (to the sink). so a plastic matrix costs three
    matmuls, like a plain linear layer. the weights are rebuilt in the backward pass instead of kept """
    @staticmethod
    def weights(w, scale, S, dt):
        return w.to(dt) if S is None else (w.to(S.dtype) - scale.to(S.dtype) * S).to(dt)

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, u, w, scale, S, K, sink, m, f):
        dt = LinearAttention._dtype(u)
        B, T, C = u.shape
        Wk = GroupLinear.weights(w, scale, S, dt) # (out, in) or (K, out, in)
        y = u.to(dt).reshape(K, (B // K) * T, C) @ Wk.transpose(-1, -2)
        ctx.save_for_backward(u, w, scale, S)
        ctx.K, ctx.sink, ctx.m, ctx.f = K, sink, m, f
        return y.view(B, T, -1)

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, gy):
        u, w, scale, S = ctx.saved_tensors
        dt = LinearAttention._dtype(u)
        B, T, C = u.shape
        K = ctx.K
        gr = gy.to(dt).reshape(K, (B // K) * T, -1)
        g = gr.transpose(1, 2) @ u.to(dt).reshape(K, (B // K) * T, C) # (K, out, in): each group's gradient
        g = g.to(torch.promote_types(g.dtype, torch.float32)) # (at least float32: it is summed into the step)
        ctx.sink[ctx.m] = g
        Wb = GroupLinear.weights(w, scale if ctx.f == 1 else scale * ctx.f, S, dt) # (keys: the step's part f times)
        du = (gr @ Wb).view(B, T, C).to(u.dtype)
        dscale = None if S is None else -(S * g).sum().to(scale.dtype)
        return du, g.sum(0).to(w.dtype), dscale, None, None, None, None, None


class GroupKV(NamedTuple):
    """ one-pass in-batch learning's weights in the attention form (objective.onepass_loss, form='attention'): group k of
    the B/K consecutive sequences of the batch runs with w - scale D_k^T U_k, the step made of its group's earlier tokens
    (U_k their inputs of this matrix, D_k the gradients of their windows' own losses with respect to its outputs), applied
    as linear attention, without building any per-group weights. with a sink, the backward pass writes the round's own
    (inputs, output gradients) per group to sink[m]: the keys and values for the windows that come later """
    w: torch.Tensor           # (out, in)
    scale: torch.Tensor       # scalar (eta of the matrix)
    U: torch.Tensor           # (K, Tw, in) or None (no step)
    D: torch.Tensor           # (K, Tw, out) or None
    K: int                    # the number of groups
    sink: dict                # None, or (u, gy) per group goes to sink[m]
    m: int                    # the matrix's index in the flat list of plastic matrices
    f: float = 1.0            # the step's part of the input gradient times f (2: the keys option)


class GroupKVLinear(torch.autograd.Function):
    """ y = u w^T - scale (u U_k^T) D_k for the sequences of group k (see GroupKV). the weight gradient is one matmul over
    the whole batch, like a plain layer; the step adds two batched matmuls in the forward pass and two in the backward
    pass, of size (tokens of the group's round) x (the group's earlier tokens) x (in + out). the gradient of scale is
    -sum_k <D_k^T U_k, g_k> = -sum (u U^T) * (gy D^T), from the score matrices (the forward pass keeps u U^T). all in the
    autocast dtype, with -scale folded into the scores (the small matrices) """
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, u, w, scale, U, D, K, sink, m, f):
        dt = LinearAttention._dtype(u)
        B, T, C = u.shape
        uc = u.to(dt)
        y = uc @ w.to(dt).T
        a = None
        if U is not None:
            ur = uc.reshape(K, (B // K) * T, C)
            a = ur @ U.to(dt).transpose(1, 2) # (K, Tr, Tw) scores
            y = torch.baddbmm(y.view(K, (B // K) * T, -1), a * (-scale).to(dt), D.to(dt)).view(B, T, -1)
        ctx.save_for_backward(u, w, scale, U, D, a)
        ctx.K, ctx.sink, ctx.m, ctx.f = K, sink, m, f
        return y

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, gy):
        u, w, scale, U, D, a = ctx.saved_tensors
        dt = LinearAttention._dtype(u)
        B, T, C = u.shape
        K = ctx.K
        gc, uc = gy.to(dt), u.to(dt)
        dw = gc.reshape(B * T, -1).T @ uc.reshape(B * T, C)
        du = gc @ w.to(dt)
        dscale = None
        if U is not None:
            gr = gc.reshape(K, (B // K) * T, -1)
            b = gr @ D.to(dt).transpose(1, 2) # (K, Tr, Tw)
            du = torch.baddbmm(du.view(K, (B // K) * T, C), b * (-scale * ctx.f).to(dt), U.to(dt)).view(B, T, C)
            acc = torch.promote_types(dt, torch.float32)
            dscale = -(a.to(acc) * b.to(acc)).sum().to(scale.dtype)
        if ctx.sink is not None: # (detached: u's history holds the other matrices' nodes, which hold the sink, a cycle)
            ctx.sink[ctx.m] = (uc.detach().reshape(K, (B // K) * T, C), gc.detach().reshape(K, (B // K) * T, -1))
        return du.to(u.dtype), dw.to(w.dtype), dscale, None, None, None, None, None, None


class ScaledInputGrad(torch.autograd.Function):
    """ matmul(u, dw) with dw (n, out, in) (one per group of B/n consecutive sequences), whose gradient with respect to
    u is multiplied by f (the gradient with respect to dw is the usual one). the keys option of one-pass in-batch
    learning (objective.onepass_loss): f = 2 adds, to the gradient that reaches a window's queries through the step, the
    same amount again for the gradient through its keys of the reverse pair """
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, u, dw, f):
        dt = LinearAttention._dtype(u)
        ctx.save_for_backward(u, dw)
        ctx.f = f
        return matmul(u.to(dt), dw.to(dt))

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, g):
        u, dw = ctx.saved_tensors
        dt = LinearAttention._dtype(u)
        n = dw.shape[0]
        B, T, C = u.shape
        gr, ur = g.to(dt).reshape(n, (B // n) * T, -1), u.to(dt).reshape(n, (B // n) * T, C)
        du = (ctx.f * (gr @ dw.to(dt))).view(B, T, C).to(u.dtype) if ctx.needs_input_grad[0] else None
        ddw = (gr.transpose(1, 2) @ ur).to(dw.dtype) if ctx.needs_input_grad[1] else None
        return du, ddw, None


def rope(x, angles):
    # architecture/layers.py's apply_rotary_emb (the whole sequence) without complex numbers, which bf16 and torch.compile
    # don't have: every pair (x1, x2) of a head's channels is rotated by its angle. computed in float32 at least
    dt = torch.promote_types(x.dtype, torch.float32)
    x1, x2 = x.to(dt).unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = angles.cos().to(dt), angles.sin().to(dt)
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2).to(x.dtype)


def attention_core(att, q, k, v):
    # architecture/layers.py's Attention on a whole sequence (full causal attention, the in-batch model's setting) between
    # the projections: from the outputs of query, key, value (B, T, C) to the input of o (B, T, C)
    B, T, C = q.shape
    q, k, v = (t.view(B, T, att.head_num, att.head_size).transpose(1, 2) for t in (q, k, v)) # (B, H, T, C/H)
    angles = att.angles[:T]
    q, k = rope(q, angles), rope(k, angles)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True) # scale 1/sqrt(C/H), like layers.py
    return out.transpose(1, 2).reshape(B, T, C)


def attention(att, x):
    return att.o(attention_core(att, att.query(x), att.key(x), att.value(x)))


def _lce_forward(h, w, y):
    # one chunk of tokens: the log normalizer and the loss of every token (float32)
    z = h @ w.T
    z = z.to(torch.promote_types(z.dtype, torch.float32))
    lse = torch.logsumexp(z, -1)
    return lse, lse - z.gather(1, y[:, None])[:, 0]


def _lce_backward(h, w, y, lse, g):
    # one chunk: the gradients with respect to h and w, from the logits recomputed (softmax minus the one-hot target)
    z = (h @ w.T).to(lse.dtype)
    d = (torch.exp(z - lse[:, None]) - (torch.arange(z.shape[1], device=z.device) == y[:, None]).to(z.dtype)) * g[:, None]
    d = d.to(h.dtype)
    return d @ w, d.T @ h


_LCE = {'forward': _lce_forward, 'backward': _lce_backward} # (torch.compiled by InBatchLM.compile_parts)


class LinearCrossEntropy(torch.autograd.Function):
    """ fused linear cross entropy (like Liger Kernel's or Apple's Cut Cross-Entropy, in plain torch): the per-token loss
    of the logits h w^T without all the logits in memory. chunks of tokens; the forward keeps only every token's log
    normalizer, the backward recomputes the chunk's logits. h (N, C), w (V, C), y (N,) -> (N,) float32. it computes the
    gradients in the backward from saved inputs, so the graph can be backpropagated more than once (pass 1 is). no
    gradients of gradients (exact mode's pass 1 uses the plain loss) """
    CHUNK = 4096

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, h, w, y):
        dt = LinearAttention._dtype(h)
        hc, wc = h.to(dt), w.to(dt)
        lse = torch.empty(h.shape[0], dtype=torch.promote_types(dt, torch.float32), device=h.device)
        loss = torch.empty_like(lse)
        for i in range(0, h.shape[0], LinearCrossEntropy.CHUNK):
            c = slice(i, i + LinearCrossEntropy.CHUNK)
            lse[c], loss[c] = _LCE['forward'](hc[c], wc, y[c])
        ctx.save_for_backward(h, w, y, lse)
        return loss

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, dloss):
        h, w, y, lse = ctx.saved_tensors
        dt = LinearAttention._dtype(h)
        hc, wc = h.to(dt), w.to(dt)
        dh = torch.empty(h.shape, dtype=dt, device=h.device)
        dw = torch.zeros(w.shape, dtype=lse.dtype, device=w.device)
        for i in range(0, h.shape[0], LinearCrossEntropy.CHUNK):
            c = slice(i, i + LinearCrossEntropy.CHUNK)
            a, b = _LCE['backward'](hc[c], wc, y[c], lse[c], dloss[c].to(lse.dtype))
            dh[c] = a
            dw += b
        return dh.to(h.dtype), dw.to(w.dtype), None


def block_pre(block, x):
    # the attention half of a block, and the input of its MLP
    h = x + attention(block.sa_heads, block.sa_norm(x))
    return h, block.ff_norm(h)


def block_full(block, x):
    # a block whose MLP isn't plastic
    h, u = block_pre(block, x)
    return h + block.ff_layer(u)


class InBatchLM(LM):
    def __init__(self, config, plastic_blocks=3, eta_init=0.1, plastic_attention=False, unit_eta=False):
        super().__init__(config, use_flex=False)
        assert config.window_size == config.seq_len, 'in-batch learning uses full attention'
        self.plastic = list(range(config.layer_num - plastic_blocks, config.layer_num))
        self.plastic_attention = plastic_attention
        self.matrices = (ATTENTION_MATRICES if plastic_attention else ()) + MLP_MATRICES
        self.log_eta = nn.Parameter(torch.full((plastic_blocks, len(self.matrices)), math.log(eta_init)))
        self.use_compiled = False # set by compile_parts; switch it off for the evaluation (many different shapes)
        self._full, self._pre, self._core = block_full, block_pre, attention_core
        self.plastic_backends = None # the attention kernels of the plastic blocks (None: torch picks)
        self.exact = False
        self.fused_loss = False # losses() with the fused linear cross entropy
        # fast_plain: when no step is applied (W None, no record), run the plastic blocks as plain compiled blocks with
        # their own weights (the same numbers; objective.bucket_loss moves the weights in place)
        self.fast_plain = False
        # unit_eta: step sizes per unit too. the step of plastic matrix m is eta_m (a_m b_m^T) * S elementwise, a_m per
        # output unit and b_m per input unit, positive and learned (log_eta_out, log_eta_in, from 1): per-parameter
        # learning rates as in Meta-SGD (Li et al. 2017), factorized, i.e. a learned diagonal preconditioner on both
        # sides of the step. fixed at test time, where the step is the same (objective.apply_step)
        self.unit_eta = unit_eta
        self._unit_read, self._unit_grads = unit_read, unit_grads # (compiled by compile_parts)
        if unit_eta:
            Ws = [w for ws in self.plastic_weights() for w in ws]
            self.log_eta_out = nn.ParameterList([nn.Parameter(torch.zeros(w.shape[0])) for w in Ws])
            self.log_eta_in = nn.ParameterList([nn.Parameter(torch.zeros(w.shape[1])) for w in Ws])

    def compile_parts(self, exact=False):
        # torch.compile the non-plastic blocks and the attention halves of the plastic blocks. the plastic matrices stay
        # outside: pass 1 takes gradients with respect to their outputs, which have to be outputs of compiled code, not
        # values inside it. exact mode takes gradients of gradients through the plastic blocks, which compiled code and
        # flash attention don't have: there only the non-plastic blocks are compiled, and the plastic blocks use the math
        # attention kernel
        import torch._dynamo, torch._functorch.config
        torch._dynamo.config.cache_size_limit = 64 # one compiled version per block (they're different modules)
        # pass 1 is backpropagated twice (for D, then for the loss), which compiled backwards that reuse their buffers can't do
        torch._functorch.config.donated_buffer = False
        self._full = torch.compile(block_full)
        self._pre = block_pre if exact else torch.compile(block_pre)
        self._core = attention_core if exact else torch.compile(attention_core)
        self._losses = torch.compile(seq_losses) # (fuses the softmax over the vocabulary)
        _LCE['forward'], _LCE['backward'] = torch.compile(_lce_forward), torch.compile(_lce_backward)
        self._unit_read, self._unit_grads = torch.compile(unit_read), torch.compile(unit_grads) # (fewer small kernels)
        self.use_compiled = True
        self.set_exact(exact)

    def set_exact(self, exact):
        self.exact = exact
        self.plastic_backends = [SDPBackend.MATH] if exact else None

    def losses(self, h, y, twice=False):
        # the per-sequence losses l_j (B,) from the final hidden states h (B, T, C) (forward(..., hidden=True)). by default
        # the compiled cross entropy on the logits; with fused_loss the fused linear cross entropy (less memory, a little
        # slower). twice: gradients of gradients will go through it (exact mode's pass 1), which neither the compiled loss
        # nor the fused one has: then the plain eager loss
        if twice:
            return seq_losses(self.lm_head(h), y)
        if self.fused_loss:
            B, T, C = h.shape
            return LinearCrossEntropy.apply(h.reshape(B * T, C), self.lm_head.weight, y.reshape(B * T)).view(B, T).mean(1)
        return (self._losses if self.use_compiled else seq_losses)(self.lm_head(h), y)

    def eta(self):
        return self.log_eta.exp() # (plastic blocks, matrices per block)

    def unit_scales(self):
        # unit_eta: (a_m, b_m) per plastic matrix (in the order of flat(plastic_weights())); None without it
        if not self.unit_eta:
            return None
        return [(o.exp(), i.exp()) for o, i in zip(self.log_eta_out, self.log_eta_in)]

    def plastic_weights(self):
        # the plastic matrices: [(the block's plastic matrices, in the order of self.matrices) per plastic block], (out, in) each
        return [tuple(getattr(getattr(self.blocks[i], mod), m).weight for mod, m in self.matrices) for i in self.plastic]

    def matrix_names(self):
        # the parameter names of the plastic matrices, in the order of flat(plastic_weights())
        return [f'blocks.{i}.{mod}.{m}.weight' for i in self.plastic for mod, m in self.matrices]

    def forward(self, idx, W=None, record=False, hidden=False, trunk=None):
        # logits (B, T, V). W: [(the plastic matrices of the block) per plastic block], each one of the forms of matmul;
        # None: the model's own.
        # record: also return, per plastic block, its input x, and for its plastic matrices (in the order of self.matrices)
        # their inputs 'U' and outputs 'A' (MLP: u, u, z and a1, a2, o; attention: the normalized block input three times
        # and the input of o, and the outputs of query, key, value, o).
        # trunk: the input of the first plastic block from an earlier pass on the same idx (rec[0]['x']). the blocks below
        # don't depend on W, so the pass can start there: the same numbers, and the blocks below are run (and
        # backpropagated through) once for all the passes
        full, pre, core = (self._full, self._pre, self._core) if self.use_compiled else (block_full, block_pre, attention_core)
        p0 = self.plastic[0]
        if trunk is None:
            x = self.token_embedding_table(idx)
            for block in self.blocks[:p0]:
                x = full(block, x)
        else:
            x = trunk
        rec = []
        for i in range(p0, len(self.blocks)):
            block = self.blocks[i]
            if i in self.plastic and not (self.fast_plain and W is None and not record):
                p = self.plastic.index(i)
                ws = W[p] if W is not None else self.plastic_weights()[p]
                Us, As = [], []
                with sdpa_kernel(self.plastic_backends) if self.plastic_backends else contextlib.nullcontext():
                    if self.plastic_attention:
                        wq, wk, wv, wo = ws[:4]
                        n = block.sa_norm(x)
                        q, k, v = matmul(n, wq), matmul(n, wk), matmul(n, wv)
                        c = core(block.sa_heads, q, k, v)
                        a = matmul(c, wo)
                        h = x + a
                        u = block.ff_norm(h)
                        Us, As = [n, n, n, c], [q, k, v, a]
                    else:
                        h, u = pre(block, x)
                w1, w2, w3 = ws[-3:]
                a1, a2 = matmul(u, w1), matmul(u, w2)
                z = block.ff_layer.silu(a1) * a2
                o = matmul(z, w3)
                if record:
                    rec.append({'x': x, 'U': Us + [u, u, z], 'A': As + [a1, a2, o]})
                x = h + o
            else:
                x = full(block, x)
        out = x if hidden else self.lm_head(x) # (hidden: the final hidden states, for losses())
        return (out, rec) if record else out


def unit_read(A, outs, ins):
    # per-unit step sizes (InBatchLM unit_eta): the step as read, A_ij a_i b_j, from log a and log b
    return [x * o.exp()[:, None] * i.exp() for x, o, i in zip(A, outs, ins)]


def unit_grads(R, G, eta):
    # per-unit step sizes, first order, R the step as read and G the readers' gradient at the moved weights: d loss / d
    # log eta_m = -eta_m sum_ij R_ij G_ij, d loss / d log a_i = -eta_m sum_j R_ij G_ij, d loss / d log b_j = -eta_m
    # sum_i R_ij G_ij
    P = [r * g for r, g in zip(R, G)]
    rows = [p.sum(1) for p in P]
    ge = -eta * torch.stack([r.sum() for r in rows])
    return ge, [-eta[k] * r for k, r in enumerate(rows)], [-eta[k] * p.sum(0) for k, p in enumerate(P)]


def seq_losses(logits, y):
    # l_j: the mean next-token loss of every sequence, (B,). (on the flattened logits: the class dimension contiguous, which
    # is much faster with a large vocabulary)
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T), reduction='none').view(B, T).mean(1)
