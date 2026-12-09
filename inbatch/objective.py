# the in-batch objective (docs/IN_BATCH_LEARNING.md section 3): every sequence is scored with the model after one plain
# SGD step, on the plastic matrices, on the OTHER sequences of its group (leave-one-out), and also after one step on a
# whole other group (the unrelated-query term).
# for one plastic matrix y = W u, the gradient of sequence j's loss is a sum of outer products over its tokens,
# g_j = sum_t delta_{j,t} u_{j,t}^T = D_j^T U_j. pass 1 (at theta, sequences independent) gives every U_j and D_j, so every
# g_j exactly. pass 2 runs every sequence with its own weights W - eta (sum of its group-mates' g_j): that is the model
# after the step, exactly, for any depth (every changed matrix is changed by a quantity computed at theta, like SGD does)
import torch
from torch.nn import functional as F
from .model import seq_losses

GRAD_MODES = ('first_order', 'keys', 'exact')


def flat(W):
    return [w for ws in W for w in ws]


def per_block(ws):
    return [tuple(ws[i:i+3]) for i in range(0, len(ws), 3)]


def plastic_grads(model, x, y, W=None, grad_mode='first_order', fixed=None):
    """ pass 1. returns the logits, the per-sequence losses l (B,), and for every plastic matrix (flat list: block by block,
    lin_1, lin_2, lin_3) the per-sequence gradients g (B, out, in) of l_j at the weights W (None: the model's own).
    grad_mode, what the outer gradient goes through: first_order: nothing (g is a constant), keys: the inputs U (D is a
    constant), exact: U and D (D with create_graph, gradients of gradients).
    fixed: for the tests, {'U': [...], 'D': [...]} used instead of the computed ones """
    with torch.enable_grad(): # (also under no_grad: the step needs the gradients of pass 1)
        logits, rec = model(x, W=W, record=True)
        l = seq_losses(logits, y)
        outs = [r[k] for r in rec for k in ('a1', 'a2', 'o')]
        D = torch.autograd.grad(l.sum(), outs, create_graph=grad_mode == 'exact', retain_graph=True)
    U = [r[k] for r in rec for k in ('u', 'u', 'z')]
    if grad_mode == 'first_order':
        U = [u.detach() for u in U]
    if fixed is not None:
        U, D = fixed.get('U', U), fixed.get('D', D)
    gs = [torch.einsum('bto,bti->boi', d, u) for d, u in zip(D, U)]
    return logits, l, gs


def inbatch_loss(model, x, y, G, grad_mode='keys', norm='sum', w_plain=1.0, w_cross=1.0, w_unrel=1.0, stats=False,
                 fixed=None, return_logits=False):
    """ x, y (B, T), B = K G, sequence b in group b // G. returns (loss, terms): the weighted mean of
    plain = mean_i l_i(theta), cross = mean_i l_i(theta_{-i}), unrel = mean_i l_i(theta - eta S_{pi(g(i))}),
    with pi(k) = k - 1 (a derangement of the groups). terms has the three losses (floats) and, with stats, logging extras """
    B = x.shape[0]
    K = B // G
    logits1, l1, gs = plastic_grads(model, x, y, grad_mode=grad_mode, fixed=fixed)
    plain = l1.mean()
    eta = model.eta().flatten()
    Ws = flat(model.plastic_weights())
    W_loo, W_unrel = [], []
    for m, (g, w) in enumerate(zip(gs, Ws)):
        S = g.view(K, G, *g.shape[1:]).sum(1) # (K, out, in) group totals
        loo = S.repeat_interleave(G, 0) - g    # (B, out, in) the sum over the other members of b's group
        other = S.roll(1, 0)                   # (K, out, in) group k gets group k-1's total (all its members share it)
        if norm == 'mean':
            loo, other = loo / max(G - 1, 1), other / G
        W_loo.append(w - eta[m] * loo)
        W_unrel.append(w - eta[m] * other)
    out = {'plain': plain}
    logits = {'plain': logits1}
    if w_cross:
        if G == 1: # no group-mates: no update
            out['cross'], logits['cross'] = plain, logits1
        else:
            logits['cross'] = model(x, W=per_block(W_loo))
            out['cross'] = seq_losses(logits['cross'], y).mean()
    if w_unrel and K > 1:
        logits['unrel'] = model(x, W=per_block(W_unrel))
        out['unrel'] = seq_losses(logits['unrel'], y).mean()
    weights = {'plain': w_plain, 'cross': w_cross, 'unrel': w_unrel}
    loss = sum(weights[k] * v for k, v in out.items()) / sum(weights[k] for k in out)
    terms = {k: v.item() for k, v in out.items()}
    if stats:
        terms.update(update_stats(gs, Ws, eta, G, norm))
    return (loss, terms, logits) if return_logits else (loss, terms)


@torch.no_grad()
def update_stats(gs, Ws, eta, G, norm):
    # the relative size of the leave-one-out update, and the cosine between the per-sequence gradients (all plastic matrices
    # together) of sequences in different groups (should be ~0: a shared direction would be the exploit of hole 5) and in
    # the same group
    B = gs[0].shape[0]
    K = B // G
    gram = sum(g.flatten(1) @ g.flatten(1).T for g in gs) # (B, B)
    n = gram.diag().sqrt()
    cos = gram / (n[:, None] * n[None, :] + 1e-30)
    group = torch.arange(B, device=cos.device) // G
    same = group[:, None] == group[None, :]
    st = {'cos_other_group': cos[~same].mean().item() if K > 1 else float('nan'),
          'cos_same_group': cos[same & ~torch.eye(B, dtype=torch.bool, device=cos.device)].mean().item() if G > 1 else float('nan')}
    if G > 1:
        rel = []
        for m, (g, w) in enumerate(zip(gs, Ws)):
            S = g.view(K, G, *g.shape[1:]).sum(1)
            loo = S.repeat_interleave(G, 0) - g
            if norm == 'mean':
                loo = loo / (G - 1)
            rel.append((eta[m] * loo.flatten(1).norm(dim=1) / w.norm()).mean())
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
    return per_block([(w - eta[m] * g).detach() for m, (w, g) in enumerate(zip(cur, S))])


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
    return per_block([(w - eta[m] * g).detach() for m, (w, g) in enumerate(zip(Ws, grads))])
