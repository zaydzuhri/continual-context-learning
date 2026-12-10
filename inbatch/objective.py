# the in-batch objective (docs/IN_BATCH_LEARNING.md sections 4-8): every sequence is scored with the model after one plain
# SGD step, on the plastic matrices, on the OTHER sequences of its group (leave-one-out), and also after one step on a
# whole other group (the unrelated-query term).
# for one plastic matrix y = W u, the gradient of sequence j's loss is a sum of outer products over its tokens,
# g_j = sum_t delta_{j,t} u_{j,t}^T = D_j^T U_j. pass 1 (at theta, sequences independent) gives every U_j and D_j, so every
# g_j exactly. pass 2 runs every sequence with its own weights W - eta (sum of its group-mates' g_j): that is the model
# after the step, exactly, for any depth (every changed matrix is changed by a quantity computed at theta, like SGD does)
import torch
from torch.nn import functional as F
from .model import seq_losses, Step, GroupStep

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


def group_grads(model, x, y, n_per_group, norm='sum', W=None):
    """ the gradient of sum_j l_j (mean with norm='mean'), l_j the mean loss over the tokens of window j, for every group of
    n_per_group consecutive windows of x (e.g. one group per file), at the weights W (None: the model's own, else per group
    (n_groups, out, in) per matrix). returns a flat list over the plastic matrices of (n_groups, out, in) """
    _, _, gs = plastic_grads(model, x, y, W=W, grad_mode='first_order')
    n_groups = x.shape[0] // n_per_group
    out = [g.view(n_groups, n_per_group, *g.shape[1:]).sum(1) for g in gs]
    return [S / n_per_group for S in out] if norm == 'mean' else out


def apply_step(model, S, eta, W=None):
    # the weights after the step: W - eta S, per block, (n_groups, out, in) each. eta: (number of plastic matrices,)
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
