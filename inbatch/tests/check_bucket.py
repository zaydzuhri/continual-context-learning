# float64 check of the bucket objective (objective.bucket_loss), with and without per-unit step sizes (InBatchLM
# unit_eta), against a reference through explicit copies (functional_call; the read step eta_m ((a_m b_m^T) * A)): the
# loss, every parameter's gradient (eta's and the per-unit scales' included) and the restored weights, over training
# steps with different group sizes, with the plastic blocks run as plastic blocks and as plain blocks (fast_plain);
# apply_step (the deployment step) against the explicit step; and the compiled per-unit helpers against the plain ones
# on the GPU. from the repo root:
#   python -m inbatch.tests.check_bucket
import torch
from torch.func import functional_call
from inbatch.model import seq_losses
from inbatch.objective import bucket_loss, n_writers, apply_step, group_grads, flat
from inbatch.tests.check_onepass import make_model, check, failures, V, T

torch.manual_seed(9)
B = 8


def split(x, y, G, frac):
    if G == 1:
        return x[:B // 2], y[:B // 2], x[B // 2:], y[B // 2:]
    Kw, h = B // G, n_writers(G, frac)
    xs, ys = x.view(Kw, G, T), y.view(Kw, G, T)
    return (xs[:, :h].reshape(-1, T), ys[:, :h].reshape(-1, T), xs[:, h:].reshape(-1, T), ys[:, h:].reshape(-1, T))


for (plastic_blocks, plastic_attention), unit_eta, frac in [(pb, u, f) for pb in ((1, False), (2, True)) for u in (False, True)
                                                            for f in (0.5, 0.25)]:
    base = make_model(plastic_blocks, plastic_attention, unit_eta=unit_eta)
    with torch.no_grad(): # (random per-unit scales, so that the check sees them)
        for q in (list(base.log_eta_out) + list(base.log_eta_in) if unit_eta else []):
            q.copy_(0.3 * torch.randn_like(q))
    names = base.matrix_names()

    def read_step(params, A, i):
        # the step of matrix i as read, from the parameters (explicitly)
        if not unit_eta:
            return A[i]
        return A[i] * params[f'log_eta_out.{i}'].exp()[:, None] * params[f'log_eta_in.{i}'].exp()

    batches = [(torch.randint(V, (B, T)), torch.randint(V, (B, T)), G) for G in (2, 4, 2, 1, 2, 8, 4)]
    tag0 = f'blocks {plastic_blocks}, attention {plastic_attention}, unit_eta {unit_eta}, write_frac {frac}'
    # apply_step against the explicit step
    S = group_grads(base, batches[0][0], batches[0][1], 2)
    eta = base.eta().detach().flatten()
    W = flat(apply_step(base, S, eta))
    pd = {k: v.detach() for k, v in base.named_parameters()}
    ref = [w.detach() - eta[m] * read_step(pd, S, m) for m, w in enumerate(flat(base.plastic_weights()))]
    check(f'{tag0}: apply_step', max((w - r).abs().max().item() for w, r in zip(W, ref)), 1e-12)
    # the reference over training steps
    params = {k: v.detach().clone().requires_grad_() for k, v in base.named_parameters()}
    prev, refs = None, []
    for x, y, G in batches:
        xw, yw, xn, yn = split(x, y, G, frac)
        eta = params['log_eta'].exp().flatten()
        total = 0.0
        if prev is not None:
            xr, yr, A = prev
            pp = dict(params)
            if A is not None:
                for i, nm in enumerate(names):
                    pp[nm] = params[nm] - eta[i] * read_step(params, A, i)
            total = seq_losses(functional_call(base, pp, (xr,)), yr).sum()
        total = total + seq_losses(functional_call(base, params, (xw,)), yw).sum()
        grads = torch.autograd.grad(total / B, list(params.values()), allow_unused=True)
        grads = [torch.zeros_like(q) if g is None else g for g, q in zip(grads, params.values())]
        newA = None
        if G > 1:
            newA = [g.detach() for g in torch.autograd.grad(seq_losses(functional_call(base, params, (xw,)), yw).sum(),
                                                            [params[nm] for nm in names])]
        refs.append((total.item() / B, dict(zip(params.keys(), grads))))
        prev = (xn, yn, newA)
    for fast in (True, False):
        m2 = make_model(plastic_blocks, plastic_attention, unit_eta=unit_eta)
        m2.load_state_dict(base.state_dict())
        m2.fast_plain = fast
        before = {k: v.detach().clone() for k, v in m2.named_parameters()}
        tag = f'{tag0}, fast_plain {fast}'
        state = {}
        for i, (x, y, G) in enumerate(batches):
            m2.zero_grad(set_to_none=True)
            l, terms = bucket_loss(m2, x, y, G, state, write_frac=frac)
            check(f'{tag}, step {i}: loss', abs(l - refs[i][0]), 1e-12)
            errs = {k: ((q.grad if q.grad is not None else torch.zeros_like(q)) - refs[i][1][k]).abs().max().item()
                    for k, q in m2.named_parameters()}
            worst = max(errs, key=errs.get)
            check(f'{tag}, step {i}: parameter gradients (worst: {worst})', errs[worst], 1e-10)
        moved = max((q.detach() - before[k]).abs().max().item() for k, q in m2.named_parameters())
        check(f'{tag}: weights restored', moved, 0)
# the compiled per-unit helpers (InBatchLM.compile_parts) against the plain ones, on the GPU in float32
if torch.cuda.is_available():
    from inbatch.model import unit_read, unit_grads
    shapes = [(64, 32), (32, 64), (32, 32)] * 3
    f32 = dict(device='cuda', dtype=torch.float32)
    A = [torch.randn(sh, **f32) for sh in shapes]
    G = [torch.randn(sh, **f32) for sh in shapes]
    o = [0.3 * torch.randn(sh[0], **f32) for sh in shapes]
    i = [0.3 * torch.randn(sh[1], **f32) for sh in shapes]
    eta = torch.rand(len(shapes), **f32)
    R, Rc = unit_read(A, o, i), torch.compile(unit_read)(A, o, i)
    check('compiled unit_read', max((r - rc).abs().max().item() for r, rc in zip(R, Rc)), 1e-5)
    out, outc = unit_grads(R, G, eta), torch.compile(unit_grads)(R, G, eta)
    check('compiled unit_grads (eta)', (out[0] - outc[0]).abs().max().item(), 1e-3)
    check('compiled unit_grads (per unit)', max((a - b).abs().max().item() for a, b in zip(out[1] + out[2], outc[1] + outc[2])),
          1e-4)
print('ALL OK' if not failures else f'FAILED: {failures}')
