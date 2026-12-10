# float64 checks of in-batch learning (docs/HANDOFF_IN_BATCH_LEARNING.md section 5, "Tests"). from the repo root:
#   python -m inbatch.tests.check_exact [--data_dir $SCRATCH/continual-context-learning/data]
# 1. exactness: pass 2's logits = the model with the leave-one-out (and the unrelated) step applied explicitly, for every
#    grad_mode and both normalizations
# 2. gradients: exact mode = autograd through the explicit construction. keys = the derivative with D frozen, first_order =
#    with U and D frozen (checked against autograd and finite differences)
# 3. leakage: sequence i's targets don't reach its own cross logits
# 4. sampler: no overlap, gaps >= T+1, nothing from held-out files in training
# 5. deployment: consolidate (two implementations, also chained) = the training rule
import os
import sys
import copy
import argparse
import torch
from torch.func import functional_call
from architecture.config import ModelConfig
from inbatch.model import InBatchLM, seq_losses
from inbatch.objective import inbatch_loss, consolidate, consolidate_autograd, flat, GRAD_MODES, FORMS
from inbatch.data import GroupSampler, FileData

p = argparse.ArgumentParser()
p.add_argument('--data_dir', default=None, help='also check the sampler on the real data')
args = p.parse_args()

torch.set_default_dtype(torch.float64)
# the plain (math) attention kernel everywhere: the checks take gradients of gradients through every block, which the fast
# kernels (flash attention, also on cpu) don't have
from torch.nn.attention import sdpa_kernel, SDPBackend
_math_only = sdpa_kernel([SDPBackend.MATH]) # (kept: the setting is undone when the context manager is deleted)
_math_only.__enter__()
torch.manual_seed(0)
B, G, T, V = 6, 3, 16, 11
K = B // G
failures = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.2e} (tol {tol:.0e})")
    if not ok:
        failures.append(name)


def make_model(plastic_blocks, plastic_attention):
    cfg = ModelConfig(vocab_size=V, seq_len=T, embed_size=32, head_num=4, layer_num=2, hidden_mult=4)
    m = InBatchLM(cfg, plastic_blocks=plastic_blocks, plastic_attention=plastic_attention)
    with torch.no_grad():
        m.log_eta.copy_(torch.log(torch.tensor(0.3)) + 0.3 * torch.randn_like(m.log_eta)) # different eta per matrix
    return m


def explicit_logits(model, params, x, y, i, sources, norm_count, create_graph=False):
    # sequence i scored by the model after one SGD step on the sequences `sources`, built the slow way: one backward per
    # source sequence, the parameter gradients summed, applied to a copy of the parameters
    ns = model.matrix_names()
    total = None
    for j in sources:
        with torch.enable_grad():
            lj = seq_losses(functional_call(model, params, (x[j:j+1],)), y[j:j+1]).sum()
            gj = torch.autograd.grad(lj, [params[n] for n in ns], create_graph=create_graph)
        total = list(gj) if total is None else [a + b for a, b in zip(total, gj)]
    eta = params['log_eta'].exp().flatten()
    new = dict(params)
    for m, n in enumerate(ns):
        new[n] = params[n] - eta[m] * total[m] / norm_count
    return functional_call(model, new, (x[i:i+1],))[0]


def explicit_loss(model, x, y, norm, w=(1.0, 1.0, 1.0)):
    # the whole in-batch objective, built the slow way (with create_graph, so its gradient is the exact one)
    params = dict(model.named_parameters())
    plain = seq_losses(functional_call(model, params, (x,)), y).mean()
    cross, unrel = [], []
    for i in range(B):
        k = i // G
        mates = [j for j in range(k * G, (k + 1) * G) if j != i]
        other = list(range(((k - 1) % K) * G, ((k - 1) % K + 1) * G))
        cross.append(seq_losses(explicit_logits(model, params, x, y, i, mates, (G - 1) if norm == 'mean' else 1, True)[None], y[i:i+1]))
        unrel.append(seq_losses(explicit_logits(model, params, x, y, i, other, G if norm == 'mean' else 1, True)[None], y[i:i+1]))
    return (w[0] * plain + w[1] * torch.cat(cross).mean() + w[2] * torch.cat(unrel).mean()) / sum(w)


def grads_of(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def max_rel(a, b):
    num = max((a[n] - b[n]).abs().max().item() for n in a)
    den = max(b[n].abs().max().item() for n in b)
    return num / den


x = torch.randint(V, (B, T))
y = torch.randint(V, (B, T))

for plastic_blocks, plastic_attention in ((1, False), (2, False), (1, True), (2, True)):
    model = make_model(plastic_blocks, plastic_attention)
    params = dict(model.named_parameters())
    print(f'===== plastic_blocks {plastic_blocks}, plastic_attention {plastic_attention}')

    # 1. exactness of the forward, every grad_mode, both normalizations
    for norm, mode, form in [(n, m, f) for n in ('sum', 'mean') for m in GRAD_MODES for f in FORMS]:
        if True:
            _, _, logits = inbatch_loss(model, x, y, G, grad_mode=mode, norm=norm, return_logits=True, form=form)
            err_c = err_u = 0.0
            for i in range(B):
                k = i // G
                mates = [j for j in range(k * G, (k + 1) * G) if j != i]
                other = list(range(((k - 1) % K) * G, ((k - 1) % K + 1) * G))
                with torch.no_grad():
                    ec = explicit_logits(model, params, x, y, i, mates, (G - 1) if norm == 'mean' else 1)
                    eu = explicit_logits(model, params, x, y, i, other, G if norm == 'mean' else 1)
                err_c = max(err_c, (logits['cross'][i] - ec).abs().max().item())
                err_u = max(err_u, (logits['unrel'][i] - eu).abs().max().item())
            check(f'exact forward, cross, {mode}, {norm}, {form}', err_c, 1e-10)
            check(f'exact forward, unrel, {mode}, {norm}, {form}', err_u, 1e-10)
        # the step changes the logits a lot (otherwise the checks above prove nothing)
        with torch.no_grad():
            print(f'     (size of the change of the cross logits: {(logits["cross"] - logits["plain"]).abs().max().item():.2e})')

    # 2. gradients
    for norm, form in [(n, f) for n in ('sum', 'mean') for f in FORMS]:
        g_exact = grads_of(model, inbatch_loss(model, x, y, G, grad_mode='exact', norm=norm, form=form)[0])
        g_ref = grads_of(model, explicit_loss(model, x, y, norm))
        check(f'gradient, exact = explicit construction, {norm}, {form}', max_rel(g_exact, g_ref), 1e-9)

        # keys / first_order: the derivative of the objective with D (and U) frozen at their values
        logits, rec = model(x, record=True)
        l = seq_losses(logits, y)
        outs = [a for r in rec for a in r['A']]
        D0 = [d.detach() for d in torch.autograd.grad(l.sum(), outs)]
        U0 = [u.detach() for r in rec for u in r['U']]
        for mode, fixed in (('keys', {'D': D0}), ('first_order', {'D': D0, 'U': U0})):
            g_mode = grads_of(model, inbatch_loss(model, x, y, G, grad_mode=mode, norm=norm, form=form)[0])
            f = lambda: inbatch_loss(model, x, y, G, grad_mode='exact', norm=norm, fixed=fixed, form=form)[0]
            g_fix = grads_of(model, f())
            check(f'gradient, {mode} = derivative with frozen {"D" if mode == "keys" else "U, D"}, {norm}, {form}', max_rel(g_mode, g_fix), 1e-12)
            # and that derivative against finite differences along a random direction
            v = {n: torch.randn_like(p) for n, p in model.named_parameters()}
            eps = 1e-5
            def shift(c):
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        p.add_(c * eps * v[n])
            shift(1)
            fp = f().item()
            shift(-2)
            fm = f().item()
            shift(1)
            fd = (fp - fm) / (2 * eps)
            an = sum((g_mode[n] * v[n]).sum().item() for n in v)
            check(f'gradient, {mode} vs finite differences (frozen values), {norm}, {form}', abs(fd - an) / abs(an), 1e-6)
        # the three modes really differ
        g_keys = grads_of(model, inbatch_loss(model, x, y, G, grad_mode='keys', norm=norm, form=form)[0])
        g_fo = grads_of(model, inbatch_loss(model, x, y, G, grad_mode='first_order', norm=norm, form=form)[0])
        print(f'     (keys vs exact: {max_rel(g_keys, g_exact):.2e}, first_order vs keys: {max_rel(g_fo, g_keys):.2e})')

    # 3. leakage: change the targets of sequence i
    with torch.no_grad():
        _, _, l0 = inbatch_loss(model, x, y, G, grad_mode='first_order', return_logits=True)
    for i in range(B):
        y2 = y.clone()
        y2[i] = (y[i] + 1 + torch.randint(V - 1, (T,))) % V
        with torch.no_grad():
            _, _, l1 = inbatch_loss(model, x, y2, G, grad_mode='first_order', return_logits=True)
        dc = (l1['cross'] - l0['cross']).abs().flatten(1).max(1).values # (B,)
        du = (l1['unrel'] - l0['unrel']).abs().flatten(1).max(1).values
        k = i // G
        group = torch.arange(B) // G
        mates = (group == k) & (torch.arange(B) != i)
        uses = group == (k + 1) % K # the group whose unrelated step is group k's
        check(f'leakage: y_{i} does not reach its own cross logits', dc[i].item(), 1e-13)
        check(f'leakage: y_{i} reaches its group-mates', -dc[mates].min().item(), -1e-6)
        check(f'leakage: y_{i} does not reach other groups (cross)', dc[group != k].max().item(), 1e-13)
        check(f'leakage: y_{i} reaches only the unrel term of group {(k + 1) % K}',
              max(du[~uses].max().item(), 1e-6 - du[uses].min().item()), 1e-13)

    # 5. deployment: consolidate on the group-mates, then score i = the cross logits; two implementations; chained steps
    for norm in ('sum', 'mean'):
        _, _, logits = inbatch_loss(model, x, y, G, grad_mode='keys', norm=norm, return_logits=True)
        eta = model.eta().flatten().detach()
        err = err_ag = 0.0
        for i in range(B):
            k = i // G
            mates = [j for j in range(k * G, (k + 1) * G) if j != i]
            W = consolidate(model, x[mates], y[mates], len(mates), eta, norm)
            Wa = consolidate_autograd(model, x[mates], y[mates], eta, norm)
            with torch.no_grad():
                err = max(err, (model(x[i:i+1], W=W) - logits['cross'][i:i+1]).abs().max().item())
            err_ag = max(err_ag, max((a[0] - b).abs().max().item() for a, b in zip(flat(W), flat(Wa))))
        check(f'deployment: consolidate on group-mates = cross logits, {norm}', err, 1e-10)
        check(f'deployment: consolidate (einsum) = consolidate_autograd, {norm}', err_ag, 1e-12)
        # two steps in a row, batched over two chains (groups), at their current weights
        W1 = consolidate(model, x, y, G, eta, norm)        # chain k: a step on group k
        W2 = consolidate(model, x.flip(0), y.flip(0), G, eta, norm, W=W1) # then a step on the reversed batch's group k
        for c in range(K):
            m2 = copy.deepcopy(model)
            for _ in range(2):
                src = slice(c * G, (c + 1) * G)
                xs, ys = (x[src], y[src]) if _ == 0 else (x.flip(0)[src], y.flip(0)[src])
                Wa = consolidate_autograd(m2, xs, ys, eta, norm)
                with torch.no_grad():
                    for w, a in zip(flat(m2.plastic_weights()), flat(Wa)):
                        w.copy_(a)
            e = max((a[c] - b).abs().max().item() for a, b in zip(flat(W2), flat(m2.plastic_weights())))
            check(f'deployment: two chained steps = autograd on a copy, chain {c}, {norm}', e, 1e-12)


# 4. sampler
class FakeFiles:
    # files of random tokens, with directories
    def __init__(self, lengths, splits, n_dirs=32):
        self.length = torch.tensor(lengths)
        self.start = torch.cumsum(torch.tensor([0] + [l + 2 for l in lengths[:-1]]), 0)
        self.tokens = torch.randint(V, (int(self.start[-1] + self.length[-1]),))
        self.files = [{'dir': f'd{i % n_dirs}', 'split': s} for i, s in enumerate(splits)]
        self.split = {s: torch.tensor([i for i, m in enumerate(self.files) if m['split'] == s]) for s in ('train', 'tune', 'report')}


def check_sampler(fd, name, T, n_batches, group_bys=('file', 'random', 'package')):
    W = T + 1
    train = set(fd.split['train'].tolist())
    file_of = lambda s: int(torch.searchsorted(fd.start, torch.tensor(s), right=True)) - 1
    for gb in group_bys:
        for Gs in (1, 2, 4, 8):
            sm = GroupSampler(fd, 'train', T, 32, gb, [Gs], seed=1)
            bad_overlap = bad_split = bad_inside = bad_files = 0
            for _ in range(n_batches):
                x, y, Gb, starts = sm.get(return_starts=True)
                assert torch.equal(x[:, 1:], y[:, :-1])
                f = [file_of(s) for s in starts.tolist()]
                for s, fi in zip(starts.tolist(), f):
                    bad_split += fi not in train
                    bad_inside += not (fd.start[fi] <= s and s + W <= fd.start[fi] + fd.length[fi])
                for k in range(32 // Gs):
                    st = sorted(starts[k * Gs:(k + 1) * Gs].tolist())
                    fs = f[k * Gs:(k + 1) * Gs]
                    if gb == 'file':
                        bad_overlap += any(b - a < W for a, b in zip(st, st[1:]))
                        bad_files += len(set(fs)) != 1
                    else:
                        bad_files += len(set(fs)) != Gs
                        if gb == 'package':
                            bad_files += len({fd.files[i]['dir'] for i in fs}) != 1
                if gb == 'file':
                    bad_files += len({f[k * Gs] for k in range(32 // Gs)}) != 32 // Gs # different files per group
            check(f'sampler {name}, {gb}, G={Gs}: overlaps / held-out / outside a file / wrong files',
                  bad_overlap + bad_split + bad_inside + bad_files, 0)


# 6. the fused linear cross entropy = the plain one (values and gradients, also backpropagated twice like pass 1)
from inbatch.model import LinearCrossEntropy
LinearCrossEntropy.CHUNK = 7 # (several chunks, the last one short)
h = torch.randn(30, 16, requires_grad=True)
w = torch.randn(11, 16, requires_grad=True)
t = torch.randint(11, (30,))
g = torch.randn(30)
ref = torch.nn.functional.cross_entropy(h @ w.T, t, reduction='none')
got = LinearCrossEntropy.apply(h, w, t)
check('fused linear cross entropy: values', (got - ref).abs().max().item(), 1e-12)
gr = torch.autograd.grad((ref * g).sum(), (h, w))
g1 = torch.autograd.grad((got * g).sum(), (h, w), retain_graph=True)
g2 = torch.autograd.grad((got * g).sum(), (h, w))
check('fused linear cross entropy: gradients', max((a - b).abs().max().item() for a, b in zip(g1, gr)), 1e-12)
check('fused linear cross entropy: second backward', max((a - b).abs().max().item() for a, b in zip(g2, gr)), 1e-12)
LinearCrossEntropy.CHUNK = 4096


lengths = torch.randint(20, 400, (600,)).tolist()
splits = ['train' if i % 10 else ('tune' if i % 20 else 'report') for i in range(600)]
check_sampler(FakeFiles(lengths, splits), 'fake', T=16, n_batches=30)
if args.data_dir:
    torch.set_default_dtype(torch.float32)
    fd = FileData(args.data_dir)
    check_sampler(fd, 'pycode_files', T=256, n_batches=20, group_bys=('file', 'random'))
    if os.path.exists(os.path.join(args.data_dir, 'pycode_tok.meta.json')):
        check_sampler(FileData(args.data_dir, 'pycode_tok'), 'pycode_tok', T=256, n_batches=20, group_bys=('file', 'random'))

print('ALL OK' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)

