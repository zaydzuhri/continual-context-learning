# float64 checks of the variants of the outer loop, against TTTE2E and against computations that don't use their code.
# small model on the CPU, a few minutes. run in a job (scripts/run_tests.sh), not on the login node
import os
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from architecture.layers import rope_angles
from architecture import ModelConfig, TTTE2E, TTTNaive, TTTTruncated, TTTTruncatedOtherSeq, TTTOneStep, TTTOneStepOtherSeq, \
    TTTParallel, TTTParallelOtherSeq, TTTPicard, TTTPicardOtherSeq, TTTParallelMixed, \
    TTTParallelMixedOtherSeq, TTTPicardMixed, TTTParallelKeys, TTTParallelKeysOtherSeq
from tests.reference.one_step_copies import TTTOneStepCopies, TTTOneStepCopiesOtherSeq

torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
V, B, T, b = 11, 3, 48, 4
n = T // b # 12 chunks
cfg = dict(vocab_size=V, seq_len=T, embed_size=16, head_num=2, layer_num=3, hidden_mult=2, window_size=8, ttt_layer_num=2,
           ttt_batch_size=b)
failures = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.1e} (tol {tol:.0e})", flush=True)
    if not ok:
        failures.append(name)


def make(cls, scale, **kw):
    # every model gets the same parameters (same seed, same parameter order)
    torch.manual_seed(0)
    m = cls(ModelConfig(**{**cfg, **kw})).double()
    for block in m.blocks: # float64 rope angles (see rope_angles)
        a = block.sa_heads
        a.angles = rope_angles(a.head_size, a.angles.shape[0], dtype=torch.float64)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if 'norm' in name:
                p.add_(0.1 * torch.randn_like(p)) # (the norms start at 1, make them do something)
            p.mul_(scale)
    return m


def grads(m, loss):
    gs = torch.autograd.grad(loss, list(m.parameters()), allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, m.parameters())]


def rel(ga, gb):
    # max relative difference between two lists of gradients
    return max(((a - c).abs().max() / (c.abs().max() + 1e-30)).item() for a, c in zip(ga, gb))


def ce(logits, targets):
    return F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))


def recorded_weights(m, fn):
    # runs fn() and records the fast weights before every ttt_step (detached)
    Ws = []
    orig = m.ttt_step
    def spy(idx, targets, kv_cache, fast_weights):
        Ws.append([[w.detach().clone() for w in ws] for ws in fast_weights])
        return orig(idx, targets, kv_cache, fast_weights)
    m.ttt_step = spy
    out = fn()
    del m.ttt_step
    return out, Ws


def inner_gradients(m, idx, targets):
    # the gradient of every inner step of TTTE2E.forward (with ttt_lr = 0 these are the gradients of every chunk at W_0,
    # with the kv cache at W_0): list over chunks of [[g (B, out, in)]]
    gs = []
    orig = torch.func.grad
    def grad_spy(fn, has_aux=False):
        g = orig(fn, has_aux=has_aux)
        def wrapped(*a):
            out = g(*a)
            gs.append([[x.detach() for x in xs] for xs in out[0]])
            return out
        return wrapped
    torch.func.grad = grad_spy
    with torch.no_grad():
        m(idx, targets)
    torch.func.grad = orig
    return gs


def lower_blocks(m, idx):
    # the input of the first TTT block
    x = m.token_embedding_table(idx)
    for block in m.blocks[:m.ttt_start]:
        x, _ = block(x)
    return x


def per_chunk(Ws):
    # list over chunks of [[w (B, out, in)]] -> [[w (B*n, out, in)]], chunk c of sequence j is row j*n + c
    return [[torch.stack([W[j][k] for W in Ws], 1).reshape(-1, *Ws[0][j][k].shape[1:]) for k in range(3)]
            for j in range(len(Ws[0]))]


def one_step_reference(m, idx, targets, gs, perm=None):
    # the one-step training loss computed from the sequential inner gradients at W_0 (gs, from inner_gradients):
    # clip every chunk's step like ttt_step, chunk t of sequence j gets the step of chunk t - o of sequence perm[j]
    o = m.source_offset
    Bq = idx.shape[0]
    norms = [torch.sqrt(sum(torch.linalg.vector_norm(g, dim=(1, 2))**2 for gs_j in gs_c for g in gs_j)) for gs_c in gs] # n x (B,)
    W0 = m.init_fast_weights(Bq)
    Ws = []
    for t in range(n):
        if t < o:
            Ws.append(W0)
            continue
        s, lr = gs[t - o], (m.ttt_lr / norms[t - o].clamp(min=1)).view(-1, 1, 1)
        p = perm if perm is not None else torch.arange(Bq)
        Ws.append([[w0 - (lr * g)[p] for w0, g in zip(ws0, s_j)] for ws0, s_j in zip(W0, s)])
    return ce(m.chunk_blocks(lower_blocks(m, idx), per_chunk(Ws)), targets)


def parallel_reference(m, mc, idx, targets, gs, perm=None):
    # the ttt_parallel loss from the sequential inner gradients at W_0 (gs): chunk t gets W_0 minus the sum of the clipped steps
    # of chunks s <= t - o (of sequence perm[j]), scored with the copies' explicit per-chunk weights (mc: TTTOneStepCopies)
    o = m.source_offset
    Bq = idx.shape[0]
    p = perm if perm is not None else torch.arange(Bq)
    norms = [torch.sqrt(sum(torch.linalg.vector_norm(g, dim=(1, 2))**2 for gs_j in gs_c for g in gs_j)) for gs_c in gs]
    W0 = m.init_fast_weights(Bq)
    Ws = []
    for t in range(n):
        W = [[w0.clone() for w0 in ws0] for ws0 in W0]
        for s_ in range(0, t - o + 1):
            lr = (m.ttt_lr / norms[s_].clamp(min=1)).view(-1, 1, 1)
            W = [[w - (lr * g)[p] for w, g in zip(ws, gs_j)] for ws, gs_j in zip(W, gs[s_])]
        Ws.append(W)
    return ce(mc.chunk_blocks(lower_blocks(mc, idx), per_chunk(Ws)), targets)


torch.manual_seed(1)
idx, tgt = torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T))
for scale in (1.0, 3.0): # with 3.0 the clipping of the inner gradient is active
    print(f'===== parameter scale {scale}')
    base = make(TTTE2E, scale)
    lb = base(idx, tgt)[1]
    gb = grads(base, lb)

    # ---- ttt_truncated
    for k in (n, n + 5):
        m = make(TTTTruncated, scale, meta_steps=k)
        l = m.train_loss(idx, tgt)
        check(f'truncated meta_steps={k} = TTTE2E: loss', abs(l - lb).item(), 1e-12)
        check(f'truncated meta_steps={k} = TTTE2E: grads', rel(grads(m, l), gb), 1e-10)
    # meta_steps = 1: the same as scoring chunk i with W_0 + (the value of W_i, as a constant)
    m = make(TTTTruncated, scale, meta_steps=1)
    l, Ws = recorded_weights(m, lambda: m.train_loss(idx, tgt))
    g1 = grads(m, l)
    kv, W0, logits = [(None, None)] * m.layer_num, m.init_fast_weights(B), []
    for i, t in enumerate(range(0, T, b)):
        Wi = [[w0 + (w - w0.detach()) for w0, w in zip(ws0, ws)] for ws0, ws in zip(W0, Ws[i])]
        lg, kv = m.predict(idx[:, t:t+b], kv, Wi)
        logits.append(lg)
    lref = ce(torch.cat(logits, 1), tgt)
    check('truncated meta_steps=1 = constant-update forward: loss', abs(l - lref).item(), 1e-12)
    check('truncated meta_steps=1 = constant-update forward: grads', rel(g1, grads(m, lref)), 1e-10)
    check('truncated meta_steps=1 has the value of TTTE2E', abs(l - lb).item(), 1e-12)

    # ---- ttt_truncated_other_seq (C2): the same as scoring sequence j with the (constant-update) weights of sequence j+1
    other = (torch.arange(B) + 1) % B
    m = make(TTTTruncatedOtherSeq, scale, meta_steps=1)
    l = m.train_loss(idx, tgt)
    kv, W0, logits = [(None, None)] * m.layer_num, m.init_fast_weights(B), []
    for i, t in enumerate(range(0, T, b)): # (Ws: the weights of the own chains, the same as in ttt_truncated above)
        Wi = [[(w0 + (w - w0.detach()))[other] for w0, w in zip(ws0, ws)] for ws0, ws in zip(W0, Ws[i])]
        lg, kv = m.predict(idx[:, t:t+b], kv, Wi)
        logits.append(lg)
    lref = ce(torch.cat(logits, 1), tgt)
    check('C2 = scoring with the weights of the next sequence: loss', abs(l - lref).item(), 1e-12)
    check('C2 = scoring with the weights of the next sequence: grads', rel(grads(m, l), grads(m, lref)), 1e-10)
    for k in (1, 3):
        m1, m2 = make(TTTTruncatedOtherSeq, scale, meta_steps=k), make(TTTTruncated, scale, meta_steps=k)
        l1, l2 = m1.train_loss(idx[:1], tgt[:1]), m2.train_loss(idx[:1], tgt[:1])
        check(f'C2 with one sequence = truncated, meta_steps={k}: grads', rel(grads(m1, l1), grads(m2, l2)), 1e-10)

    # ---- ttt_naive = TTTE2E with test-time learning rate 0
    base0 = make(TTTE2E, scale, ttt_lr=0.0)
    l0 = base0(idx, tgt)[1]
    m = make(TTTNaive, scale)
    l = m.train_loss(idx, tgt)
    check('naive = TTTE2E at ttt_lr 0: loss', abs(l - l0).item(), 1e-12)
    check('naive = TTTE2E at ttt_lr 0: grads', rel(grads(m, l), grads(base0, l0)), 1e-10)

    # ---- the copy version of ttt_one_step (tests/reference/one_step_copies.py), against the sequential computation
    m = make(TTTOneStepCopies, scale)
    # the per-chunk pass with the weights of the sequential chain gives the logits of the sequential forward
    (logits_seq, _), Ws = recorded_weights(base, lambda: base(idx, tgt))
    with torch.no_grad():
        logits_par = m.chunk_blocks(lower_blocks(m, idx), per_chunk(Ws)).reshape(-1, V)
    check('copies: chunk pass with the sequential weights = sequential forward: logits',
          (logits_par - logits_seq).abs().max().item(), 1e-10)
    # the per-chunk gradients (all at once, with the context pass) = the sequential inner gradients at ttt_lr 0
    gs = inner_gradients(base0, idx, tgt)
    _, _, gp = m.chunk_gradients(idx, tgt)
    err = 0
    for c in range(n):
        for g_par, g_seq in zip(gp, [g for gs_j in gs[c] for g in gs_j]):
            err = max(err, ((g_par.view(B, n, *g_par.shape[1:])[:, c] - g_seq).abs().max() / g_seq.abs().max()).item())
    check('copies: chunk gradients = sequential inner gradients at W_0', err, 1e-10)
    # the whole loss, from the sequential inner gradients (clipping and shifting done here)
    for o in (None, 1, 5):
        m = make(TTTOneStepCopies, scale, source_offset=o)
        check(f'copies: loss = reference from the sequential gradients (source_offset {m.source_offset})',
              abs(m.train_loss(idx, tgt) - one_step_reference(m, idx, tgt, gs)).item(), 1e-12)
    m = make(TTTOneStepCopiesOtherSeq, scale)
    check('copies C4: loss = reference with the steps of the next sequence',
          abs(m.train_loss(idx, tgt) - one_step_reference(m, idx, tgt, gs, perm=(torch.arange(B) + 1) % B)).item(), 1e-12)

    # ---- ttt_one_step (low-rank steps) = the copy version, and its gradients = the sequential ones
    m = make(TTTOneStep, scale)
    check('one_step default source_offset = ceil(window / b) + 1 = 3', abs(m.source_offset - 3), 0)
    _, factors = m.chunk_gradients(idx, tgt)
    err = 0
    for c in range(n):
        g_low = [d.view(B, n, b, -1)[:, c].transpose(1, 2) @ x.view(B, n, b, -1)[:, c] for fs in factors for d, x in fs]
        for g_l, g_seq in zip(g_low, [g for gs_j in gs[c] for g in gs_j]):
            err = max(err, ((g_l - g_seq).abs().max() / g_seq.abs().max()).item())
    check('one_step low-rank chunk gradients = sequential inner gradients at W_0', err, 1e-10)
    for cls, ref_cls, kw in [(TTTOneStep, TTTOneStepCopies, {}), (TTTOneStep, TTTOneStepCopies, dict(source_offset=1)),
                             (TTTOneStep, TTTOneStepCopies, dict(first_order=False)),
                             (TTTOneStepOtherSeq, TTTOneStepCopiesOtherSeq, {}),
                             (TTTOneStepOtherSeq, TTTOneStepCopiesOtherSeq, dict(first_order=False))]:
        m, mr = make(cls, scale, **kw), make(ref_cls, scale, **kw)
        l, lr_ = m.train_loss(idx, tgt), mr.train_loss(idx, tgt)
        check(f'{cls.__name__} {kw} = copies: loss', abs(l - lr_).item(), 1e-12)
        check(f'{cls.__name__} {kw} = copies: grads', rel(grads(m, l), grads(mr, lr_)), 1e-10)
    m = make(TTTOneStep, scale, ttt_lr=0.0)
    mn = make(TTTNaive, scale)
    l, ln = m.train_loss(idx, tgt), mn.train_loss(idx, tgt)
    check('one_step at ttt_lr 0 = naive: loss', abs(l - ln).item(), 1e-12)
    check('one_step at ttt_lr 0 = naive: grads', rel(grads(m, l), grads(mn, ln)), 1e-10)
    # exact (V3): the gradient = finite differences of the loss. first-order (V4) must not match
    for first_order in (False, True):
        m = make(TTTOneStep, scale, first_order=first_order)
        g = grads(m, m.train_loss(idx, tgt))
        torch.manual_seed(5)
        err = 0
        for _ in range(2):
            v = [torch.randn_like(p) for p in m.parameters()]
            dd = sum((gi * vi).sum() for gi, vi in zip(g, v)).item()
            eps = 1e-7
            with torch.no_grad():
                for p, vi in zip(m.parameters(), v): p.add_(eps * vi)
            lp = m.train_loss(idx, tgt).detach().item()
            with torch.no_grad():
                for p, vi in zip(m.parameters(), v): p.sub_(2 * eps * vi)
            lm = m.train_loss(idx, tgt).detach().item()
            with torch.no_grad():
                for p, vi in zip(m.parameters(), v): p.add_(eps * vi)
            fd = (lp - lm) / (2 * eps)
            print(f'     first_order={first_order}: directional derivative {dd:.8e}, finite differences {fd:.8e}')
            err = max(err, abs(dd - fd) / abs(fd))
        if first_order:
            print(f'     (first-order is not the exact gradient: rel diff {err:.1e}, should be clearly > 0)')
        else:
            check('one_step exact (V3) gradient = finite differences', err, 1e-5)
    m1, m2 = make(TTTOneStepOtherSeq, scale), make(TTTOneStep, scale)
    l1, l2 = m1.train_loss(idx[:1], tgt[:1]), m2.train_loss(idx[:1], tgt[:1])
    check('C4 with one sequence = one_step: grads', rel(grads(m1, l1), grads(m2, l2)), 1e-10)

    # ---- ttt_parallel (V6) and its control C6: = the sum of the sequential gradients at W_0, scored with explicit weights
    mc = make(TTTOneStepCopies, scale)
    for cls, kw, perm in [(TTTParallel, {}, None), (TTTParallel, dict(source_offset=3), None),
                          (TTTParallelOtherSeq, {}, (torch.arange(B) + 1) % B)]:
        m = make(cls, scale, **kw)
        check(f'{cls.__name__} {kw} loss = reference from the sequential gradients',
              abs(m.train_loss(idx, tgt) - parallel_reference(m, mc, idx, tgt, gs, perm)).item(), 1e-12)
    m, mn = make(TTTParallel, scale, ttt_lr=0.0), make(TTTNaive, scale)
    l, ln = m.train_loss(idx, tgt), mn.train_loss(idx, tgt)
    check('parallel at ttt_lr 0 = naive: grads', rel(grads(m, l), grads(mn, ln)), 1e-10)
    m = make(TTTParallel, scale, first_order=False)
    g = grads(m, m.train_loss(idx, tgt))
    torch.manual_seed(5)
    v = [torch.randn_like(p) for p in m.parameters()]
    dd = sum((gi * vi).sum() for gi, vi in zip(g, v)).item()
    eps = 1e-7
    with torch.no_grad():
        for p, vi in zip(m.parameters(), v): p.add_(eps * vi)
    lp = m.train_loss(idx, tgt).detach().item()
    with torch.no_grad():
        for p, vi in zip(m.parameters(), v): p.sub_(2 * eps * vi)
    lm = m.train_loss(idx, tgt).detach().item()
    fd = (lp - lm) / (2 * eps)
    check(f'parallel exact gradient = finite differences ({dd:.8e} vs {fd:.8e})', abs(dd - fd) / abs(fd), 1e-5)

    # ---- ttt_picard (V7) and its control C7: 1 iteration = ttt_parallel, n - 1 iterations = the sequential inner loop
    def same(name, ma, la, mb, lb_):
        check(f'{name}: loss', abs(la - lb_).item(), 1e-12)
        check(f'{name}: grads', rel(grads(ma, la), grads(mb, lb_)), 1e-10)
    for fo in (True, False):
        m, mp = make(TTTPicard, scale, picard_iters=1, first_order=fo), make(TTTParallel, scale, first_order=fo)
        same(f'picard 1 iteration = parallel (first_order {fo})', m, m.train_loss(idx, tgt), mp, mp.train_loss(idx, tgt))
    m, mn = make(TTTPicard, scale, picard_iters=0), make(TTTNaive, scale)
    same('picard 0 iterations = naive', m, m.train_loss(idx, tgt), mn, mn.train_loss(idx, tgt))
    mt = make(TTTTruncated, scale, meta_steps=1)
    for k in (n - 1, n + 2):
        m = make(TTTPicard, scale, picard_iters=k)
        same(f'picard {k} iterations (first-order) = truncated meta_steps=1', m, m.train_loss(idx, tgt), mt, mt.train_loss(idx, tgt))
    m = make(TTTPicard, scale, picard_iters=n - 1, first_order=False)
    same(f'picard {n - 1} iterations (exact) = TTTE2E', m, m.train_loss(idx, tgt), base, base(idx, tgt)[1])
    for k in (2, n - 2):
        m = make(TTTPicard, scale, picard_iters=k)
        print(f'     picard {k} iterations: loss {m.train_loss(idx, tgt).item():.10f} vs TTTE2E {lb.item():.10f} (not exact yet)')
    m, mc2 = make(TTTPicardOtherSeq, scale, picard_iters=n - 1), make(TTTTruncatedOtherSeq, scale, meta_steps=1)
    same(f'C7 with {n - 1} iterations = C2 meta_steps=1', m, m.train_loss(idx, tgt), mc2, mc2.train_loss(idx, tgt))
    m1, m2 = make(TTTPicardOtherSeq, scale), make(TTTPicard, scale)
    l1, l2 = m1.train_loss(idx[:1], tgt[:1]), m2.train_loss(idx[:1], tgt[:1])
    check('C7 with one sequence = picard: grads', rel(grads(m1, l1), grads(m2, l2)), 1e-10)

    # ---- ttt_parallel_mixed (V8): exact through no step = parallel first-order, through all of them = parallel exact
    for k, fo in ((0, True), (n - 1, False), (n + 3, False)):
        m, mp = make(TTTParallelMixed, scale, meta_steps=k), make(TTTParallel, scale, first_order=fo)
        same(f'parallel_mixed meta_steps={k} = parallel (first_order {fo})', m, m.train_loss(idx, tgt), mp, mp.train_loss(idx, tgt))
    m, mp = make(TTTParallelMixed, scale, meta_steps=2), make(TTTParallel, scale)
    check('parallel_mixed meta_steps=2 has the loss of parallel', abs(m.train_loss(idx, tgt) - mp.train_loss(idx, tgt)).item(), 1e-12)
    m, mp = make(TTTParallelMixedOtherSeq, scale, meta_steps=0), make(TTTParallelOtherSeq, scale)
    same('C8 meta_steps=0 = C6', m, m.train_loss(idx, tgt), mp, mp.train_loss(idx, tgt))
    m1, m2 = make(TTTParallelMixedOtherSeq, scale, meta_steps=2), make(TTTParallelMixed, scale, meta_steps=2)
    l1, l2 = m1.train_loss(idx[:1], tgt[:1]), m2.train_loss(idx[:1], tgt[:1])
    check('C8 with one sequence = parallel_mixed: grads', rel(grads(m1, l1), grads(m2, l2)), 1e-10)

    # ---- ttt_picard_mixed (V9): 1 iteration = parallel_mixed, no exact step = picard first-order
    m, mp = make(TTTPicardMixed, scale, picard_iters=1, meta_steps=2), make(TTTParallelMixed, scale, meta_steps=2)
    same('picard_mixed 1 iteration = parallel_mixed', m, m.train_loss(idx, tgt), mp, mp.train_loss(idx, tgt))
    m, mp = make(TTTPicardMixed, scale, picard_iters=3, meta_steps=0), make(TTTPicard, scale, picard_iters=3)
    same('picard_mixed meta_steps=0 = picard first-order', m, m.train_loss(idx, tgt), mp, mp.train_loss(idx, tgt))
    m, mp = make(TTTPicardMixed, scale, picard_iters=2, meta_steps=2), make(TTTPicard, scale, picard_iters=2)
    check('picard_mixed 2 iterations has the loss of picard', abs(m.train_loss(idx, tgt) - mp.train_loss(idx, tgt)).item(), 1e-12)
    m = make(TTTPicardMixed, scale, picard_iters=n - 1, meta_steps=3)
    check(f'picard_mixed {n - 1} iterations has the loss of TTTE2E', abs(m.train_loss(idx, tgt) - lb).item(), 1e-12)

    # ---- ttt_parallel_keys (V10): the loss of parallel, the exact gradient of it with every D_s held at its value
    class FrozenValues(TTTParallelKeys):
        # the D_s of the first call are kept for the later ones: the loss is then a plain function of the parameters
        frozen = None
        def chunk_gradients(self, idx, targets):
            x_ttt, factors = super().chunk_gradients(idx, targets)
            if self.frozen is None:
                self.frozen = [[d.detach() for d, _ in fs] for fs in factors]
            return x_ttt, [[(d, x) for d, (_, x) in zip(ds, fs)] for ds, fs in zip(self.frozen, factors)]
    m, mp = make(TTTParallelKeys, scale), make(TTTParallel, scale)
    l = m.train_loss(idx, tgt)
    check('parallel_keys has the loss of parallel', abs(l - mp.train_loss(idx, tgt)).item(), 1e-12)
    g = grads(m, l)
    print(f'     parallel_keys vs parallel first-order: grads rel diff {rel(g, grads(mp, mp.train_loss(idx, tgt))):.1e} (should be > 0)')
    mf = make(FrozenValues, scale)
    check('parallel_keys = frozen values: grads', rel(grads(mf, mf.train_loss(idx, tgt)), g), 1e-10)
    torch.manual_seed(5)
    v = [torch.randn_like(p) for p in mf.parameters()]
    dd = sum((gi * vi).sum() for gi, vi in zip(g, v)).item()
    with torch.no_grad():
        for p, vi in zip(mf.parameters(), v): p.add_(eps * vi)
    lp = mf.train_loss(idx, tgt).detach().item()
    with torch.no_grad():
        for p, vi in zip(mf.parameters(), v): p.sub_(2 * eps * vi)
    lm = mf.train_loss(idx, tgt).detach().item()
    fd = (lp - lm) / (2 * eps)
    check(f'parallel_keys gradient = finite differences with D fixed ({dd:.8e} vs {fd:.8e})', abs(dd - fd) / abs(fd), 1e-5)
    m1, m2 = make(TTTParallelKeysOtherSeq, scale), make(TTTParallelKeys, scale)
    l1, l2 = m1.train_loss(idx[:1], tgt[:1]), m2.train_loss(idx[:1], tgt[:1])
    check('C10 with one sequence = parallel_keys: grads', rel(grads(m1, l1), grads(m2, l2)), 1e-10)
    m, mp = make(TTTParallelKeysOtherSeq, scale), make(TTTParallelOtherSeq, scale)
    check('C10 has the loss of C6', abs(m.train_loss(idx, tgt) - mp.train_loss(idx, tgt)).item(), 1e-12)

print('ALL OK' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)
