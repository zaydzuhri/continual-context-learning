# float64 check of one-pass in-batch learning (objective.onepass_loss). from the repo root:
#   python -m inbatch.tests.check_onepass
# the reference, built the slow way: for every group, its windows one at a time, each scored with explicit copies of the
# parameters moved by -eta times the summed gradients of the group's earlier windows (each gradient taken at the weights
# that window ran with, by autograd on the copies, and then held constant). then autograd of the mean loss with respect to
# all parameters (log_eta included). onepass_loss must give the same loss and the same parameter gradients
import torch
from torch.func import functional_call
from architecture.config import ModelConfig
from inbatch.model import InBatchLM, seq_losses, ScaledInputGrad, matmul
from inbatch.objective import onepass_loss, stream_loss, stream_staleness

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
T, V = 16, 11
failures = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.2e} (tol {tol:.0e})")
    if not ok:
        failures.append(name)


def make_model(plastic_blocks, plastic_attention, unit_eta=False):
    cfg = ModelConfig(vocab_size=V, seq_len=T, embed_size=32, head_num=4, layer_num=2, hidden_mult=4)
    m = InBatchLM(cfg, plastic_blocks=plastic_blocks, plastic_attention=plastic_attention, unit_eta=unit_eta)
    with torch.no_grad():
        m.log_eta.copy_(torch.log(torch.tensor(0.3)) + 0.3 * torch.randn_like(m.log_eta)) # different eta per matrix
    return m


def reference(model, x, y, G, rounds=None):
    params = dict(model.named_parameters())
    names = model.matrix_names()
    eta = params['log_eta'].exp().flatten()
    B = x.shape[0]
    R = G if rounds is None else min(rounds, G)
    bounds = [p * G // R for p in range(R + 1)]
    total = 0
    for k in range(B // G):
        S = {nm: torch.zeros_like(params[nm]) for nm in names}
        for q in range(R):
            new = {nm: torch.zeros_like(params[nm]) for nm in names}
            for r in range(bounds[q], bounds[q + 1]):
                b = k * G + r
                p = dict(params)
                for m, nm in enumerate(names):
                    p[nm] = params[nm] - eta[m] * S[nm]
                l = seq_losses(functional_call(model, p, (x[b:b+1],)), y[b:b+1]).sum()
                g = torch.autograd.grad(l, [p[nm] for nm in names], retain_graph=True)
                for nm, gj in zip(names, g):
                    new[nm] = new[nm] + gj.detach()
                total = total + l
            S = {nm: S[nm] + new[nm] for nm in names}
    loss = total / B
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True) # (G = 1: no step, eta unused)
    return loss.item(), {nm: g if g is not None else torch.zeros_like(params[nm]) for nm, g in zip(params, grads)}


for plastic_blocks, plastic_attention in ((1, False), (2, False), (1, True), (2, True)):
    model = make_model(plastic_blocks, plastic_attention)
    for G, rounds in ((1, None), (2, None), (3, None), (3, 2), (4, 2)):
        B = 2 * G
        x, y = torch.randint(V, (B, T)), torch.randint(V, (B, T))
        ref_loss, ref_grads = reference(model, x, y, G, rounds)
        for form in ('copies', 'attention'):
            model.zero_grad(set_to_none=True)
            loss, terms = onepass_loss(model, x, y, G, rounds=rounds, form=form)
            tag = f'{form}, blocks {plastic_blocks}, attention {plastic_attention}, G {G}, rounds {rounds}'
            check(f'{tag}: loss', abs(loss - ref_loss), 1e-12)
            err = max(((p.grad if p.grad is not None else torch.zeros_like(p)) - ref_grads[nm]).abs().max().item()
                      for nm, p in model.named_parameters())
            scale = max(g.abs().max().item() for g in ref_grads.values())
            check(f'{tag}: parameter gradients (relative)', err / scale, 1e-10)
            eta_grad = model.log_eta.grad if model.log_eta.grad is not None else torch.zeros_like(model.log_eta)
            eta_err = (eta_grad - ref_grads['log_eta']).abs().max().item()
            check(f'{tag}: log_eta gradient', eta_err, 1e-12)

# the keys option: the same gradients in both forms
model = make_model(2, True)
for G, rounds in ((4, None), (4, 2)):
    x, y = torch.randint(V, (2 * G, T)), torch.randint(V, (2 * G, T))
    grads = {}
    for form in ('copies', 'attention'):
        model.zero_grad(set_to_none=True)
        onepass_loss(model, x, y, G, rounds=rounds, keys=True, form=form)
        grads[form] = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
    err = max((a - b).abs().max().item() for a, b in zip(grads['copies'], grads['attention']))
    check(f'keys, G {G}, rounds {rounds}: attention form = copies form', err, 1e-12)

# the keys option's matmul: the usual gradient for dw, f times the usual one for u
u, dw = torch.randn(6, 5, 4, requires_grad=True), torch.randn(3, 7, 4, requires_grad=True)
gout = torch.randn(6, 5, 7)
ref = torch.autograd.grad((matmul(u, dw) * gout).sum(), (u, dw))
got = torch.autograd.grad((ScaledInputGrad.apply(u, dw, 2.0) * gout).sum(), (u, dw))
check('keys matmul: value', (ScaledInputGrad.apply(u, dw, 2.0) - matmul(u, dw)).abs().max().item(), 1e-12)
check('keys matmul: gradient of u doubled', (got[0] - 2 * ref[0]).abs().max().item(), 1e-12)
check('keys matmul: gradient of dw unchanged', (got[1] - ref[1]).abs().max().item(), 1e-12)
# the options run (one plastic block): keys, and the unrelated step with a carried state
model = make_model(1, True)
carry = {}
for G, rounds in ((2, None), (3, None), (4, 2)):
    x, y = torch.randint(V, (2 * G, T)), torch.randint(V, (2 * G, T))
    model.zero_grad(set_to_none=True)
    loss, terms = onepass_loss(model, x, y, G, rounds=rounds, keys=True, p_unrel=1.0, carry=carry)
    check(f'options keys + unrel, G {G}: finite', 0.0 if all(torch.isfinite(p.grad).all() for p in model.parameters()
                                                             if p.grad is not None) else 1.0, 0)
    print('   terms', {k: round(v, 4) for k, v in terms.items()})

# halves in the attention form with the unrelated term from the same batch: the later round of group k reads the step
# of group src(k) (the next group, cyclically) where unrel[k]
def reference_unrel(model, x, y, G, *unrels): # (several masks: the second round once per mask)
    params = dict(model.named_parameters())
    names = model.matrix_names()
    eta = params['log_eta'].exp().flatten()
    B, K, h = x.shape[0], x.shape[0] // G, G // 2
    total, S = 0, []
    for k in range(K): # first round: every group's step, at the model's own weights
        Sk = {nm: torch.zeros_like(params[nm]) for nm in names}
        for b in range(k * G, k * G + h):
            l = seq_losses(functional_call(model, dict(params), (x[b:b+1],)), y[b:b+1]).sum()
            g = torch.autograd.grad(l, [params[nm] for nm in names], retain_graph=True)
            Sk = {nm: Sk[nm] + gj.detach() for nm, gj in zip(names, g)}
            total = total + l
        S.append(Sk)
    for unrel in unrels:
        for k in range(K): # second round: the own step, or the next group's
            src = (k + 1) % K if unrel[k] else k
            p = dict(params)
            for m, nm in enumerate(names):
                p[nm] = params[nm] - eta[m] * S[src][nm]
            for b in range(k * G + h, (k + 1) * G):
                total = total + seq_losses(functional_call(model, p, (x[b:b+1],)), y[b:b+1]).sum()
    loss = total / B
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    return loss.item(), {nm: g if g is not None else torch.zeros_like(params[nm]) for nm, g in zip(params, grads)}

for plastic_blocks, plastic_attention in ((1, False), (2, True)):
    model = make_model(plastic_blocks, plastic_attention)
    G, K = 4, 3
    x, y = torch.randint(V, (K * G, T)), torch.randint(V, (K * G, T))
    unrel = torch.tensor([True, False, True])
    ref_loss, ref_grads = reference_unrel(model, x, y, G, unrel)
    model.zero_grad(set_to_none=True)
    loss, terms = onepass_loss(model, x, y, G, rounds=2, form='attention', p_unrel=unrel)
    tag = f'attention, unrelated step from the same batch, blocks {plastic_blocks}, attention {plastic_attention}'
    check(f'{tag}: loss', abs(loss - ref_loss), 1e-12)
    err = max(((q.grad if q.grad is not None else torch.zeros_like(q)) - ref_grads[nm]).abs().max().item()
              for nm, q in model.named_parameters())
    check(f'{tag}: parameter gradients', err, 1e-10)
    print('   terms', {k: round(v, 4) for k, v in terms.items()})
    # the unrelated pass: the second round once more, every group with the next group's step
    none, every = torch.zeros(K, dtype=torch.bool), torch.ones(K, dtype=torch.bool)
    ref_loss, ref_grads = reference_unrel(model, x, y, G, none, every)
    model.zero_grad(set_to_none=True)
    loss, terms = onepass_loss(model, x, y, G, rounds=2, form='attention', unrel_pass=True)
    tag = f'attention, unrelated pass, blocks {plastic_blocks}, attention {plastic_attention}'
    check(f'{tag}: loss', abs(loss - ref_loss), 1e-12)
    err = max(((q.grad if q.grad is not None else torch.zeros_like(q)) - ref_grads[nm]).abs().max().item()
              for nm, q in model.named_parameters())
    check(f'{tag}: parameter gradients', err, 1e-10)
    print('   terms', {k: round(v, 4) for k, v in terms.items()})

# the stream objective: 3 training steps at fixed parameters (no optimizer step in between). row b reads the summed
# gradients of its group's earlier windows (from the earlier steps), and starts a new group where first[b]
# with writes: the write/read split (a row whose window writes runs without the step and adds its gradient to it; a row
# whose window doesn't only reads it), in the copies form and in the attention form (stream_attention, which keeps the
# writing windows' tokens; the second schedule grows a row's keys, reads two windows, and restarts a row's group)
FIRSTS = ([True, True], [False, True], [False, False])
WRITES = ([True, True], [True, True], [False, False])
FIRSTS2 = ([True, True], [False, False], [False, True], [False, False])
WRITES2 = ([True, True], [True, False], [False, True], [False, False])
for plastic_blocks, plastic_attention, firsts, writes, form in ((1, False, FIRSTS, None, 'copies'),
                                                                (2, True, FIRSTS, None, 'copies'),
                                                                (2, True, FIRSTS, WRITES, 'copies'),
                                                                (2, True, FIRSTS, WRITES, 'attention'),
                                                                (2, True, FIRSTS2, WRITES2, 'attention'),
                                                                (1, False, FIRSTS2, WRITES2, 'copies')):
    model = make_model(plastic_blocks, plastic_attention)
    params = dict(model.named_parameters())
    names = model.matrix_names()
    state, S_ref, hist = {}, [None, None], []
    for t, first in enumerate(firsts):
        x, y = torch.randint(V, (2, T)), torch.randint(V, (2, T))
        model.zero_grad(set_to_none=True)
        write = None if writes is None else torch.tensor(writes[t])
        loss, _ = stream_loss(model, x, y, torch.tensor(first), state, write=write, form=form)
        eta = params['log_eta'].exp().flatten()
        total = 0
        for b in range(2):
            if first[b]:
                S_ref[b] = {nm: torch.zeros_like(params[nm]) for nm in names}
            reads = not first[b] if writes is None else not writes[t][b]
            p = dict(params)
            for m, nm in enumerate(names):
                p[nm] = params[nm] - eta[m] * S_ref[b][nm] * reads
            l = seq_losses(functional_call(model, p, (x[b:b+1],)), y[b:b+1]).sum()
            g = torch.autograd.grad(l, [p[nm] for nm in names], retain_graph=True)
            if writes is None or writes[t][b]:
                S_ref[b] = {nm: S_ref[b][nm] + gj.detach() for nm, gj in zip(names, g)}
            total = total + l
        ref = torch.autograd.grad(total / 2, list(params.values()), allow_unused=True)
        tag = f'stream {form}, blocks {plastic_blocks}, attention {plastic_attention}, writes {writes is not None}, step {t}'
        check(f'{tag}: loss', abs(loss - total.item() / 2), 1e-12)
        err = max(((q.grad if q.grad is not None else torch.zeros_like(q)) -
                   (r if r is not None else torch.zeros_like(q))).abs().max().item() for q, r in zip(params.values(), ref))
        check(f'{tag}: parameter gradients', err, 1e-10)
        hist.append((x, y, torch.tensor(first), write))
    # the staleness diagnostic at the same fixed parameters: the recomputed step is the carried one (row 0 continues
    # a group that started 2 steps ago; the parameters did not change). with writes: both rows read
    if form != 'copies' or firsts is not FIRSTS:
        continue
    x, y = torch.randint(V, (2, T)), torch.randint(V, (2, T))
    if writes is None:
        st = stream_staleness(model, x, y, torch.tensor([False, True]), state, hist)
    else:
        st = stream_staleness(model, x, y, torch.tensor([False, False]), state, hist, write=torch.tensor([False, False]))
    check(f'stream staleness, blocks {plastic_blocks}, writes {writes is not None}: recomputed step', st['stale/rel_diff'], 1e-10)
    check(f'stream staleness, blocks {plastic_blocks}, writes {writes is not None}: loss',
          abs(st['stale/loss_carried'] - st['stale/loss_fresh']), 1e-12)

print('ALL OK' if not failures else f'FAILED: {failures}')
