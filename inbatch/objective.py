# the in-batch objective (docs/IN_BATCH_LEARNING.md sections 4-8): every sequence is scored with the model after one plain
# SGD step, on the plastic matrices, on the OTHER sequences of its group (leave-one-out), and also after one step on a
# whole other group (the unrelated-query term).
# for one plastic matrix y = W u, the gradient of sequence j's loss is a sum of outer products over its tokens,
# g_j = sum_t delta_{j,t} u_{j,t}^T = D_j^T U_j. pass 1 (at theta, sequences independent) gives every U_j and D_j, so every
# g_j exactly. pass 2 runs every sequence with its own weights W - eta (sum of its group-mates' g_j): that is the model
# after the step, exactly, for any depth (every changed matrix is changed by a quantity computed at theta, like SGD does)
import torch
from torch.nn import functional as F
from .model import seq_losses, Step, GroupStep, GroupWeights, GroupKV

GRAD_MODES = ('first_order', 'keys', 'exact')
# how pass 2 applies the step (all three give the same numbers):
# - attention: no weight copies. (W - eta sum_j D_j^T U_j) u = W u - eta sum_j D_j^T (U_j u): linear attention of every
#   token's input u (query) over the tokens of the windows j in the step (keys: their inputs U_j, values: their output
#   gradients D_j), one partner window at a time (model.LinearAttention: memory like flash attention)
# - attention_naive: the same, with all the partners' keys and values gathered at once (the test reference)
# - chunkwise: the same linear attention computed chunkwise (model.GroupStep): across windows through the group's state
#   (its summed gradient, one (out, in) matrix per group), within a window by attention over its own tokens. cheaper than
#   attention when the matrices are small compared to the group's tokens (in out < (G - 1) T (in + out) / 2, roughly)
# - copies: one copy of every plastic matrix per window (the first implementation)
FORMS = ('attention', 'attention_naive', 'chunkwise', 'copies')


def flat(W):
    return [w for ws in W for w in ws]


def per_block(ws, n):
    # a flat list over the plastic matrices back to one tuple per block, n matrices per block (len(model.matrices))
    return [tuple(ws[i:i+n]) for i in range(0, len(ws), n)]


def pass1(model, x, y, W=None, grad_mode='first_order', fixed=None):
    """ pass 1. returns the final hidden states (B, T, C), the per-sequence losses l (B,), the input of the first plastic
    block (the trunk: pass 2 starts there, see model.forward), and for every plastic matrix (flat list: block by block,
    model.matrices) its inputs U (B, T, in) and the gradients D (B, T, out) of the sum of the l_j with respect to its
    outputs, at the weights W (None: the model's own). window j's gradient of that matrix is g_j = D_j^T U_j.
    (the flat list: block by block, in the order of model.matrices, e.g. lin_1, lin_2, lin_3)
    grad_mode, what the outer gradient goes through: first_order: nothing (U and D are constants), keys: the inputs U (D is
    a constant), exact: U and D (D with create_graph, gradients of gradients).
    fixed: for the tests, {'U': [...], 'D': [...]} used instead of the computed ones """
    with torch.enable_grad(): # (also under no_grad: the step needs the gradients of pass 1)
        h, rec = model(x, W=W, record=True, hidden=True)
        l = model.losses(h, y, twice=grad_mode == 'exact')
        outs = [a for r in rec for a in r['A']]
        D = torch.autograd.grad(l.sum(), outs, create_graph=grad_mode == 'exact', retain_graph=True)
    U = [u for r in rec for u in r['U']]
    if grad_mode == 'first_order':
        U = [u.detach() for u in U]
    if fixed is not None:
        U, D = fixed.get('U', U), fixed.get('D', D)
    return h, l, rec[0]['x'], list(U), list(D)


def per_seq_grads(U, D):
    # every window's gradient of every plastic matrix, (B, out, in) each. at least float32: in bf16 the group sums and
    # S - g_i of the copies form would lose the small group-mates' gradients
    gs = [torch.einsum('bto,bti->boi', d, u) for d, u in zip(D, U)]
    return [g.to(torch.promote_types(g.dtype, torch.float32)) for g in gs]


def plastic_grads(model, x, y, W=None, grad_mode='first_order', fixed=None):
    # pass 1 with the per-window gradients: (logits, l, gs)
    h, l, _, U, D = pass1(model, x, y, W, grad_mode, fixed)
    return h, l, per_seq_grads(U, D)


def inbatch_loss(model, x, y, G, grad_mode='keys', norm='sum', w_plain=1.0, w_cross=1.0, w_unrel=1.0, stats=False,
                 fixed=None, return_logits=False, form='attention'):
    """ x, y (B, T), B = K G, sequence b in group b // G. returns (loss, terms): the weighted mean of
    plain = mean_i l_i(theta), cross = mean_i l_i(theta_{-i}), unrel = mean_i l_i(theta - eta S_{pi(g(i))}),
    with pi(k) = k - 1 (a derangement of the groups). terms has the three losses (floats) and, with stats, logging extras """
    B = x.shape[0]
    K = B // G
    h1, l1, trunk, U, D = pass1(model, x, y, grad_mode=grad_mode, fixed=fixed)
    plain = l1.mean()
    eta = model.eta().flatten()
    Ws = flat(model.plastic_weights())
    c_loo, c_unrel = (1 / max(G - 1, 1), 1 / G) if norm == 'mean' else (1.0, 1.0)
    if form == 'copies':
        W_loo, W_unrel = [], []
        for m, (g, w) in enumerate(zip(per_seq_grads(U, D), Ws)):
            S = g.view(K, G, *g.shape[1:]).sum(1) # (K, out, in) group totals
            loo = S.repeat_interleave(G, 0) - g    # (B, out, in) the sum over the other members of b's group
            other = S.roll(1, 0)                   # (K, out, in) group k gets group k-1's total (all its members share it)
            # the weights w - eta loo, kept as the pair (w, eta loo) (see model.matmul)
            W_loo.append((w, eta[m] * c_loo * loo))
            W_unrel.append((w, eta[m] * c_unrel * other))
    elif form == 'chunkwise':
        W_loo = [GroupStep(w, u, d, G, True, False, eta[m] * c_loo) for m, (w, u, d) in enumerate(zip(Ws, U, D))]
        W_unrel = [GroupStep(w, u, d, G, False, True, eta[m] * c_unrel) for m, (w, u, d) in enumerate(zip(Ws, U, D))]
    else:
        # the windows whose gradients make up each window's step: its group-mates, and all of the previous group
        b = torch.arange(B, device=x.device)
        group, pos = b // G, b % G
        mates = group[:, None] * G + (pos[:, None] + torch.arange(1, G, device=x.device)) % G # (B, G-1)
        prev = ((group[:, None] - 1) % K) * G + torch.arange(G, device=x.device)            # (B, G)
        naive = form == 'attention_naive'
        W_loo = [Step(w, u, d, mates, eta[m] * c_loo, naive) for m, (w, u, d) in enumerate(zip(Ws, U, D))]
        W_unrel = [Step(w, u, d, prev, eta[m] * c_unrel, naive) for m, (w, u, d) in enumerate(zip(Ws, U, D))]
    out = {'plain': plain}
    hs = {'plain': h1} # (the final hidden states; the logits only for return_logits)
    if w_cross:
        if G == 1: # no group-mates: no update
            out['cross'], hs['cross'] = plain, h1
        else:
            hs['cross'] = model(x, W=per_block(W_loo, len(model.matrices)), hidden=True, trunk=trunk)
            out['cross'] = model.losses(hs['cross'], y).mean()
    if w_unrel and K > 1:
        hs['unrel'] = model(x, W=per_block(W_unrel, len(model.matrices)), hidden=True, trunk=trunk)
        out['unrel'] = model.losses(hs['unrel'], y).mean()
    weights = {'plain': w_plain, 'cross': w_cross, 'unrel': w_unrel}
    loss = sum(weights[k] * v for k, v in out.items()) / sum(weights[k] for k in out)
    terms = {k: v.item() for k, v in out.items()}
    if stats:
        terms.update(update_stats(U, D, Ws, eta, G, norm))
    if return_logits:
        return loss, terms, {k: model.lm_head(h) for k, h in hs.items()}
    return loss, terms


def onepass_loss(model, x, y, G, rounds=None, keys=False, p_unrel=0.0, carry=None, form='copies', write=None, w_read=1.0,
                 unrel_pass=False):
    """ one-pass in-batch learning (docs/ONE_PASS_IN_BATCH_LEARNING.md). x, y (B, T), B = K G, sequence b in group b // G
    (the same batches as inbatch_loss). the windows of every group are split into `rounds` consecutive parts (default G:
    one window per round), run one round after another like the micro-batches of gradient accumulation: round p has its
    part of every group, and runs with the weights W - eta (the summed gradients of the group's windows of the earlier
    rounds). each window's gradient comes from its own backward pass, at the weights its round ran with. the first round
    runs with the model's own weights. with rounds = 2: the first half of every group writes a step (at the model's own
    weights, like the deployment step) and the second half reads it. one forward and one backward pass per window, all at
    the same parameters (the optimizer steps after the whole batch). the steps are constants for the training gradient
    (first_order).
    keys: the step's part of the input gradients counted twice (the keys option, in expectation over the window order).
    p_unrel: the probability that a group's first round runs with the step of a group of the previous batch (an
    unrelated file) instead of no step. carry: a dict that keeps the groups' steps for the next batch (needed for p_unrel).
    calls backward itself: the parameters' .grad add up over the rounds (zero them before). returns (the mean loss over
    all windows, terms) with floats: 'first' the mean loss of the first round's windows that ran without a step, 'unrel'
    of those that ran with an unrelated step, 'later' of the other windows.
    form: 'copies' builds every group's weights w - eta S_k (model.GroupLinear); 'attention' never builds them and applies
    the step as linear attention over the group's earlier tokens (model.GroupKVLinear): cheaper with many small groups,
    and the step is not rounded into bf16 weights. the same values and gradients. in this form, p_unrel is the
    probability that a group's later rounds read the step of another group of the same batch (see onepass_attention).
    write: with 2 rounds, the number of windows of each group in the first round (default G/2; 1: the first window
    writes the step and all the others read it, the deployment step on one window) """
    if form == 'attention':
        return onepass_attention(model, x, y, G, rounds, keys, write, unrel=p_unrel, w_read=w_read, unrel_pass=unrel_pass)
    assert w_read == 1.0, 'w_read: attention form only'
    B = x.shape[0]
    K = B // G
    R, bounds = round_bounds(G, rounds, write)
    xs, ys = x.view(K, G, -1), y.view(K, G, -1)
    Ws = flat(model.plastic_weights())
    n = len(model.matrices)
    S = None # per plastic matrix: (K, out, in), the summed gradients of every group's windows so far
    unrel = torch.zeros(K, dtype=torch.bool, device=x.device)
    prev = carry.get('S') if (p_unrel > 0 and carry is not None) else None
    if prev is not None:
        # the first round: the step of group k (mod its K) of the previous batch, with probability p_unrel, else none
        unrel = torch.rand(K, device=x.device) < p_unrel
        S = [s[torch.arange(K, device=x.device) % s.shape[0]] * unrel.to(s.dtype)[:, None, None] for s in prev]
    sums = {'first': 0.0, 'unrel': 0.0, 'later': 0.0}
    for p in range(R):
        Gp = bounds[p + 1] - bounds[p]
        xp = xs[:, bounds[p]:bounds[p + 1]].reshape(K * Gp, -1) # (group by group: one set of weights per group)
        yp = ys[:, bounds[p]:bounds[p + 1]].reshape(K * Gp, -1)
        eta = model.eta().flatten() # (again every round: each round's backward frees its graph)
        sink = {}
        W = per_block([GroupWeights(w, eta[m], None if S is None else S[m], K, sink, m, 2.0 if keys else 1.0)
                       for m, w in enumerate(Ws)], n)
        l = model.losses(model(xp, W=W, hidden=True), yp) # (K Gp,)
        (l.sum() / B).backward()
        # every group's summed gradient of every matrix over the round's windows (of their own losses l_j): (K, out, in)
        g = [sink[m] * B for m in range(len(Ws))]
        S = g if (S is None or p == 0) else [s + gj for s, gj in zip(S, g)] # (round 0: an unrelated step isn't kept)
        if p == 0:
            u = unrel.repeat_interleave(Gp)
            sums['unrel'] += l[u].sum().item()
            sums['first'] += l[~u].sum().item()
        else:
            sums['later'] += l.sum().item()
    if carry is not None:
        carry['S'] = S
    n_unrel = int(unrel.sum()) * bounds[1]
    # (diagnostics, as in stream_loss: the largest step of a group relative to its matrix, the largest window loss)
    step_rel_max = max((eta[m].detach() * S[m].flatten(1).norm(dim=1) / w.detach().float().norm()).max().item()
                       for m, w in enumerate(Ws)) if R > 1 else 0.0
    terms = {'first': sums['first'] / max(K * bounds[1] - n_unrel, 1)}
    if n_unrel:
        terms['unrel'] = sums['unrel'] / n_unrel
    if R > 1:
        terms['later'] = sums['later'] / (K * (G - bounds[1]))
        terms['step_rel_max'] = step_rel_max
    return sum(sums.values()) / B, terms


def round_bounds(G, rounds=None, write=None):
    # the rounds of onepass_loss: their number R, and bounds such that round p has windows bounds[p] to bounds[p+1] - 1
    R = G if rounds is None else min(rounds, G)
    if write is not None and R == 2:
        return R, [0, min(write, G - 1), G]
    return R, [p * G // R for p in range(R + 1)]


def onepass_attention(model, x, y, G, rounds=None, keys=False, write=None, unrel=0.0, w_read=1.0, unrel_pass=False):
    # onepass_loss in the attention form (see there): per plastic matrix, every group's earlier tokens (U: inputs, D: the
    # gradients of their windows' own losses with respect to the outputs) are the keys and values of the later rounds.
    # unrel: the probability that a group's later rounds read the step of another group of the same batch (the next
    # group, cyclically) instead of their own: the unrelated term of the two-pass objective, from the same batch and the
    # same parameters. (or a (K,) bool tensor: which groups). w_read: the weight of the later rounds' losses in the
    # training loss (the windows that read a step), against 1 for the first round's. unrel_pass: run the last round a
    # second time, every group with the next group's step (the unrelated term on top of the own step, like two-pass;
    # one more forward and backward pass of those windows)
    B = x.shape[0]
    K = B // G
    R, bounds = round_bounds(G, rounds, write)
    xs, ys = x.view(K, G, -1), y.view(K, G, -1)
    Ws = flat(model.plastic_weights())
    n = len(model.matrices)
    U, D = [None] * len(Ws), [None] * len(Ws)
    if not torch.is_tensor(unrel):
        unrel = torch.rand(K, device=x.device) < unrel if K > 1 and unrel > 0 else torch.zeros(K, dtype=torch.bool, device=x.device)
    src = torch.where(unrel, (torch.arange(K, device=x.device) + 1) % K, torch.arange(K, device=x.device)) # whose step
    sums = {'first': 0.0, 'later': 0.0, 'unrel': 0.0}
    shift = (torch.arange(K, device=x.device) + 1) % K
    extra = unrel_pass and R > 1 and K > 1
    for p in range(R + extra):
        q = min(p, R - 1) # (the extra pass repeats the last round)
        Gp = bounds[q + 1] - bounds[q]
        xp = xs[:, bounds[q]:bounds[q + 1]].reshape(K * Gp, -1)
        yp = ys[:, bounds[q]:bounds[q + 1]].reshape(K * Gp, -1)
        eta = model.eta().flatten()
        sink = {} if p < R - 1 else None # (the last round's tokens are nobody's step)
        sp = shift if p == R else src
        W = per_block([GroupKV(w, eta[m], None if U[m] is None else U[m][sp], None if D[m] is None else D[m][sp], K, sink,
                               m, 2.0 if keys else 1.0) for m, w in enumerate(Ws)], n)
        l = model.losses(model(xp, W=W, hidden=True), yp) # (K Gp,)
        wp = 1.0 if p == 0 else w_read
        (wp * l.sum() / B).backward()
        if p == R: # (the unrelated pass)
            sums['unrel'] += l.sum().item()
            continue
        if sink is not None:
            for m in range(len(Ws)):
                u, gy = sink[m]
                gy = gy * (B / wp) # (the gradients of the windows' own losses l_j)
                U[m] = u if U[m] is None else torch.cat([U[m], u], 1)
                D[m] = gy if D[m] is None else torch.cat([D[m], gy], 1)
        if p == 0:
            sums['first'] += l.sum().item()
        else:
            lg = l.view(K, Gp)
            sums['later'] += lg[~unrel].sum().item()
            sums['unrel'] += lg[unrel].sum().item()
    terms = {'first': sums['first'] / (K * bounds[1])}
    k_unrel = int(unrel.sum())
    n_unrel = k_unrel * (G - bounds[1]) + (K * (G - bounds[R - 1]) if extra else 0) # (windows run with another's step)
    if R > 1 and k_unrel < K:
        terms['later'] = sums['later'] / ((K - k_unrel) * (G - bounds[1]))
    if R > 1 and n_unrel > 0:
        terms['unrel'] = sums['unrel'] / n_unrel
    return sum(sums.values()) / B, terms


def stream_loss(model, x, y, first, state, keys=False, p_unrel=0.0, p_drop=0.0, write=None, form='copies'):
    """ one-pass in-batch learning across training steps (docs/ONE_PASS_IN_BATCH_LEARNING.md, data.StreamSampler). every
    row b of the batch is a stream of windows: the windows of one group (one file), one per training step, then the next
    group. row b runs with the weights W - eta S_b, S_b the summed gradients of the row's earlier windows of its group,
    each taken in its own backward pass in an earlier training step (so with older parameters). a row whose window starts
    a new group runs with no step, or with probability p_unrel with the previous group's S_b (an unrelated step). any other
    row runs with no step with probability p_drop (its gradient still joins S_b), so that a share of about p_drop of the
    windows trains the model without a step. one forward and one backward pass per window. state: a dict that keeps the
    S_b between training steps. calls backward itself, returns (the mean loss, terms) like onepass_loss.
    write (B,) bool (data.StreamSampler's write/read split): a row whose window writes runs with no step and adds its
    gradient to S_b; a row whose window doesn't only reads S_b. then every step is made of gradients taken at the
    model's own weights (none at weights already moved by the step), as at deployment. None: every window does both.
    form 'attention': see stream_attention (the write/read split only, no unrelated steps or step dropout) """
    if form == 'attention':
        assert write is not None and p_unrel == 0 and p_drop == 0, 'the attention form needs --onepass_write'
        return stream_attention(model, x, y, first, write, state, keys)
    B = x.shape[0]
    eta = model.eta().flatten()
    Ws = flat(model.plastic_weights())
    n = len(model.matrices)
    S = state.get('S') # (B, out, in) per matrix: every row's step so far (carried on whole; S_run is what runs now)
    S_run = None
    unrel = torch.zeros(B, dtype=torch.bool, device=x.device)
    drop = torch.zeros(B, dtype=torch.bool, device=x.device)
    if S is not None:
        unrel = first & (torch.rand(B, device=x.device) < p_unrel)
        drop = ~first & (torch.rand(B, device=x.device) < p_drop)
        reads = ~first if write is None else ~write
        keep = ((reads & ~drop) | unrel).to(S[0].dtype)[:, None, None]
        S_run = [s * keep for s in S]
    sink = {}
    W = per_block([GroupWeights(w, eta[m], None if S_run is None else S_run[m], B, sink, m, 2.0 if keys else 1.0)
                   for m, w in enumerate(Ws)], n)
    l = model.losses(model(x, W=W, hidden=True), y) # (B,)
    l.mean().backward()
    g = [sink[m] * B for m in range(len(Ws))] # every row's gradient of its own loss, (B, out, in)
    # the next step's S: the row's group so far (a row that started a group starts its sum here)
    new = (~first).to(g[0].dtype)[:, None, None]
    add = 1.0 if write is None else write.to(g[0].dtype)[:, None, None]
    state['S'] = [gj * add for gj in g] if S is None else [s * new + gj * add for s, gj in zip(S, g)]
    plain = first & ~unrel
    terms = {'first': l[plain].mean().item() if plain.any() else float('nan')}
    if unrel.any():
        terms['unrel'] = l[unrel].mean().item()
    if write is not None:
        reads = ~write & ~drop
        terms['first'] = l[write].mean().item() # (here: the windows that ran without a step, the writers)
        if reads.any():
            terms['later'] = l[reads].mean().item()
    elif (~first & ~drop).any():
        terms['later'] = l[~first & ~drop].mean().item()
    if drop.any():
        terms['dropped'] = l[drop].mean().item()
    # the largest step (relative to its matrix, over rows and matrices) and the largest row loss: a row whose steps grow
    # window by window (the sequential steps diverge) shows here first
    if S_run is not None:
        terms['step_rel_max'] = max((eta[m].detach() * S_run[m].flatten(1).norm(dim=1) / w.detach().float().norm()).max().item()
                                    for m, w in enumerate(Ws))
    terms['row_loss_max'] = l.max().item()
    return l.mean().item(), terms


def stream_attention(model, x, y, first, write, state, keys=False):
    """ stream_loss in the attention form, for the write/read split only (see there). per plastic matrix, every row keeps
    its group's writing windows so far as keys and values: their inputs U (B, Tw, in) and the gradients of their own
    losses with respect to the outputs D (B, Tw, out), and a reading row runs with them as linear attention
    (model.GroupKVLinear, one group per row). no per-row weights are built. a writing row runs with no step and adds its
    tokens at the end of its row's keys; a row that starts a group forgets them. state: a dict that keeps U, D and the
    number of windows c (B,) each row has written """
    B, T = x.shape
    eta = model.eta().flatten()
    Ws = flat(model.plastic_weights())
    n = len(model.matrices)
    U, D, c = state.get('U'), state.get('D'), state.get('c')
    D_run = None
    if U is not None:
        keep = (~first)[:, None, None]
        U, D, c = [u * keep for u in U], [d * keep for d in D], c * (~first) # (a new group starts from nothing)
        D_run = [d * (~write)[:, None, None] for d in D] # (only the reading rows read)
    sink = {}
    W = per_block([GroupKV(w, eta[m], None if U is None else U[m], None if U is None else D_run[m], B, sink, m,
                           2.0 if keys else 1.0) for m, w in enumerate(Ws)], n)
    l = model.losses(model(x, W=W, hidden=True), y) # (B,)
    l.mean().backward()
    # the writing rows' tokens go to positions c T ... (c + 1) T of their row's keys and values
    c = torch.zeros(B, dtype=torch.long, device=x.device) if c is None else c
    Tw = T * int((c + write).max())
    rows = write.nonzero().squeeze(1)
    pos = c[rows, None] * T + torch.arange(T, device=x.device) # (rows, T)
    newU, newD = [], []
    for m in range(len(Ws)):
        u, gy = sink[m] # (B, T, in), (B, T, out)
        old = [None, None] if U is None else [U[m], D[m]]
        for i, (prev, cur) in enumerate(((old[0], u), (old[1], gy * B))): # (gy B: the gradients of the rows' own losses)
            buf = cur.new_zeros(B, Tw, cur.shape[-1])
            if prev is not None:
                k = min(Tw, prev.shape[1])
                buf[:, :k] = prev[:, :k]
            buf[rows[:, None], pos] = cur[rows]
            (newU if i == 0 else newD).append(buf)
    c = c + write
    if Tw == 0:
        state.pop('U', None), state.pop('D', None), state.pop('c', None)
    else:
        state['U'], state['D'], state['c'] = newU, newD, c
    terms = {'first': l[write].mean().item() if write.any() else float('nan')} # (the writers, which ran with no step)
    if (~write).any():
        terms['later'] = l[~write].mean().item()
    terms['row_loss_max'] = l.max().item()
    return l.mean().item(), terms


@torch.no_grad()
def stream_staleness(model, x, y, first, state, hist, write=None):
    """ a diagnostic for stream_loss: how out of date the carried step is. for every row whose window continues a group
    that started within hist (the earlier batches (x, y, first), oldest first), recompute the row's step at the current
    weights, by the same rule (window by window, each at the step of the windows before it), and compare it with the
    carried step state['S'], whose gradients were taken with older parameters. no step dropout or unrelated steps (those
    change the rule). with the write/read split (write, and hist entries (x, y, first, write)): the rows whose window
    reads, and the recomputed step is the sum of the group's writing windows' gradients at the current weights. returns
    the relative difference of the two steps, their cosine, and the mean loss of the rows' current windows with no step,
    the carried step and the recomputed step """
    S = state.get('S')
    if S is None or not hist:
        return {}
    B = x.shape[0]
    eta = model.eta().flatten().detach()
    Ws = [w.detach() for w in flat(model.plastic_weights())]
    n = len(model.matrices)
    firsts = torch.stack([h[2] for h in hist]) # (H, B)
    idx = torch.arange(len(hist), device=x.device)[:, None].expand_as(firsts)
    start = torch.where(firsts, idx, -1).max(0).values # (B,) where the row's group started (-1: before hist)
    rows = (~first if write is None else ~write) & (start >= 0)
    if not rows.any():
        return {}
    fresh = [torch.zeros_like(s) for s in S]
    for i, (xi, yi, _, *wi) in enumerate(hist):
        on = rows & (start <= i)
        if write is not None:
            on = on & wi[0] # (only the writing windows make the step, each at the model's own weights)
        if not on.any():
            continue
        sink = {}
        with torch.enable_grad(): # (the gradients the parameters get here are cleared before the training step)
            W = per_block([GroupWeights(w, eta[m], None if write is not None else fresh[m], B, sink, m)
                           for m, w in enumerate(Ws)], n)
            l = model.losses(model(xi, W=W, hidden=True), yi)
            (l * on).sum().backward()
        fresh = [f + sink[m].to(f.dtype) * on[:, None, None] for m, f in enumerate(fresh)]
    sq = lambda v: sum((t[rows].double() ** 2).sum() for t in v)
    diff = sq([a - b for a, b in zip(S, fresh)])
    dot = sum((a[rows].double() * b[rows].double()).sum() for a, b in zip(S, fresh))
    out = {'stale/rel_diff': (diff / sq(fresh)).sqrt().item(), 'stale/cos': (dot / (sq(S) * sq(fresh)).sqrt()).item(),
           'stale/rows': rows.float().mean().item()}
    for name, St in (('none', None), ('carried', S), ('fresh', fresh)):
        W = per_block([GroupWeights(w, eta[m], None if St is None else St[m], B, {}, m) for m, w in enumerate(Ws)], n)
        out[f'stale/loss_{name}'] = model.losses(model(x, W=W, hidden=True), y)[rows].mean().item()
    return out


@torch.no_grad()
def update_stats(U, D, Ws, eta, G, norm):
    # the relative size of the leave-one-out update, and the cosine between the per-sequence gradients (all plastic matrices
    # together) of sequences in different groups (should be ~0: a shared direction would be the exploit of hole 5) and in
    # the same group. one matrix at a time (the per-window gradients are big)
    B = U[0].shape[0]
    K = B // G
    gram, rel = 0, []
    for m, (u, d, w) in enumerate(zip(U, D, Ws)):
        g = torch.einsum('bto,bti->boi', d.float(), u.float()) # (B, out, in)
        gram = gram + g.flatten(1) @ g.flatten(1).T
        if G > 1:
            S = g.view(K, G, *g.shape[1:]).sum(1)
            loo = S.repeat_interleave(G, 0) - g
            if norm == 'mean':
                loo = loo / (G - 1)
            rel.append((eta[m] * loo.flatten(1).norm(dim=1) / w.norm()).mean())
        del g
    n = gram.diag().sqrt()
    cos = gram / (n[:, None] * n[None, :] + 1e-30)
    group = torch.arange(B, device=cos.device) // G
    same = group[:, None] == group[None, :]
    st = {'cos_other_group': cos[~same].mean().item() if K > 1 else float('nan'),
          'cos_same_group': cos[same & ~torch.eye(B, dtype=torch.bool, device=cos.device)].mean().item() if G > 1 else float('nan')}
    if G > 1:
        st['update_rel_size'] = torch.stack(rel).mean().item()
    return st


def n_writers(G, frac):
    # the writing windows of a group of G (the first ones; the rest read at the next training step): the share frac of
    # the group, at least 1 and at most G - 1 (G = 1: 0, no step)
    if G == 1:
        return 0
    return max(1, min(G - 1, round(G * frac)))


def bucket_loss(model, x, y, G, state, write_frac=0.5):
    """ in-batch learning across training steps with one bucket. every group of G windows of one file is split: its first
    windows (the share write_frac) write at this training step, the rest are kept and read at the next one. the readers
    run at w - eta A, A the summed gradient of all writers' own losses of the previous training step (first-order MAML
    with the inner step on all of the previous batch's writers); the writers run at w and their gradient is the next A.
    two plain passes: the plastic weights are moved in place for the readers' pass and restored for the writers' pass, so
    both run through the compiled blocks (model.fast_plain) and the extra cost is A and a copy of the plastic weights.
    with model.unit_eta the step is eta (a b^T) * A (per-unit step sizes), as in apply_step at test time.
    state: a dict that keeps the queue of (readers x, y, A or None). backpropagates itself (the gradients are in .grad);
    returns the loss as a float and the terms """
    B, T = x.shape
    q = state.setdefault('queue', [])
    prev = q.pop(0) if q else None
    if G == 1: # (one window per file: no step; the second half reads nothing at the next training step)
        xw, yw, xn, yn = x[:B // 2], y[:B // 2], x[B // 2:], y[B // 2:]
    else:
        Kw, h = B // G, n_writers(G, write_frac)
        xs, ys = x.view(Kw, G, T), y.view(Kw, G, T)
        xw, yw = xs[:, :h].reshape(Kw * h, T), ys[:, :h].reshape(Kw * h, T)
        xn, yn = xs[:, h:].reshape(-1, T), ys[:, h:].reshape(-1, T)
    params = flat(model.plastic_weights())
    Ws = [w.detach() for w in params] # (the same storage: in-place changes move the parameters)
    eta = model.eta().detach().flatten()
    vals, gr = {}, None
    if prev is not None:
        xr, yr, A = prev
        if A is not None and model.unit_eta: # (per-unit step sizes, as in apply_step)
            A = model._unit_read(A, [p.detach() for p in model.log_eta_out], [p.detach() for p in model.log_eta_in])
        if A is not None: # move to the fast weights (and keep the slow ones to restore them exactly)
            saved = state.setdefault('saved', [torch.empty_like(w) for w in Ws])
            torch._foreach_copy_(saved, Ws)
            torch._foreach_sub_(Ws, torch._foreach_mul(A, list(eta.unbind())))
        lr = model.losses(model(xr, hidden=True), yr)
        (lr.sum() / B).backward()
        gr = [w.grad for w in params] # (the readers' gradient (at the fast weights), set aside for the writers' pass)
        for w in params:
            w.grad = None
        if A is not None:
            torch._foreach_copy_(Ws, saved)
            # d loss / d log_eta = eta * d loss / d eta = -eta <A, g> (A here the step as read, per-unit scales in it)
            if not model.unit_eta:
                ge = -eta * torch.stack([torch.vdot(a.flatten(), g.flatten()) for a, g in zip(A, gr)])
            else: # (and the per-unit step sizes' gradients)
                ge, go, gi = model._unit_grads(A, gr, eta)
                for par, d in zip(list(model.log_eta_out) + list(model.log_eta_in), go + gi):
                    par.grad = d if par.grad is None else par.grad + d
            lg = model.log_eta
            lg.grad = ge.view_as(lg) if lg.grad is None else lg.grad + ge.view_as(lg)
        vals['later' if A is not None else 'plain_later'] = lr.mean()
        vals['sum'] = lr.sum()
    lw = model.losses(model(xw, hidden=True), yw)
    (lw.sum() / B).backward()
    vals['first'] = lw.mean()
    vals['sum'] = lw.sum() + vals.get('sum', 0.0)
    # the gradient of the sum of the writers' own losses (no step after a batch with groups of 1)
    newA = torch._foreach_mul([w.grad for w in params], float(B)) if G > 1 else None
    if gr is not None:
        for w, g in zip(params, gr):
            w.grad.add_(g)
    q.append((xn, yn, newA))
    vals = dict(zip(vals, torch.stack([v.detach().to(eta.dtype) for v in vals.values()]).tolist())) # (one sync)
    return vals.pop('sum') / B, vals


def group_grads(model, x, y, n_per_group, norm='sum', W=None):
    """ the gradient of sum_j l_j (mean with norm='mean'), l_j the mean loss over the tokens of window j, for every group of
    n_per_group consecutive windows of x (e.g. one group per file), at the weights W (None: the model's own, else per group
    (n_groups, out, in) per matrix). returns a flat list over the plastic matrices of (n_groups, out, in) """
    _, _, gs = plastic_grads(model, x, y, W=W, grad_mode='first_order')
    n_groups = x.shape[0] // n_per_group
    out = [g.view(n_groups, n_per_group, *g.shape[1:]).sum(1) for g in gs]
    return [S / n_per_group for S in out] if norm == 'mean' else out


def apply_step(model, S, eta, W=None):
    # the weights after the step: W - eta S, per block, (n_groups, out, in) each. eta: (number of plastic matrices,).
    # with model.unit_eta, the per-unit step sizes too: W - eta (a b^T) * S
    U = model.unit_scales()
    if U is not None:
        S = [s * a.to(s.dtype)[:, None] * b.to(s.dtype) for s, (a, b) in zip(S, U)]
    cur = flat(W) if W is not None else flat(model.plastic_weights())
    return per_block([(w - eta[m] * g).detach() for m, (w, g) in enumerate(zip(cur, S))], len(model.matrices))


def consolidate(model, x, y, n_per_group, eta, norm='sum', W=None):
    """ deployment: one plain SGD step on the plastic matrices, on the windows x, y, at the weights W, for every group of
    n_per_group consecutive windows (see group_grads). the same rule as training """
    return apply_step(model, group_grads(model, x, y, n_per_group, norm, W), eta, W)


def consolidate_autograd(model, x, y, eta, norm='sum'):
    # the same step for ONE group (all the windows of x), with ordinary autograd on the parameters (for the tests)
    with torch.enable_grad():
        Ws = flat(model.plastic_weights())
        l = seq_losses(model(x), y)
        grads = torch.autograd.grad(l.sum() if norm == 'sum' else l.mean(), Ws)
    return per_block([(w - eta[m] * g).detach() for m, (w, g) in enumerate(zip(Ws, grads))], len(model.matrices))
