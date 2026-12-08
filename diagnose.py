# diagnostics of trained TTT models (the "Diagnostics" of docs/HANDOFF_ONE_STEP.md, plus one for ttt_picard), on fixed
# validation batches. for every run given:
# 1. picard: the loss of K picard iterations (ttt_picard) for several K, next to the loss of test-time TTT (K = n-1 is exact).
#    how far the parallel approximations of the inner loop are from the test-time trajectory, for this model. and K=1 (the
#    parallel rule) with the steps of another sequence: how much of the parallel rule's gain is sequence-specific
# 2. alignment: the cosine between the TTT gradients at W_0 of two chunks s < t of the same sequence, by distance t - s, and
#    of two chunks of different sequences. meta-learning should make the same-sequence ones larger. and the norms of the
#    inner gradients: how often the clipping of the step is active (it scales the second-order terms by 1/norm)
# 3. first-order terms: summed over all chunk pairs s < t of a sequence, the term first-order keeps, sum H_t g_s =
#    grad_W sum g_t . sg(g_s) ("learn to use what was stored"), and the one it drops, sum H_s g_t ("learn what to store"),
#    at W_0 on the fast weights, averaged over the batch: their norms and their cosine
# with --recall, only 3., on the recall probe's [A, F, A] sequences, over the pairs (first A, second A) and over all pairs
#   python diagnose.py V1_e2e-12120378 V2_fo-12120379 ...    (run names in runs/; needs a GPU, so in a job)
# writes diagnostics/<run>.json
import os
import json
import argparse
import torch
from architecture import ModelConfig, TTTPicard
from data import load_tokens, Batches
from evaluation import load_weights, recall_batches

SCRATCH = os.environ.get('SCRATCH', '.')
ROOT = os.path.join(SCRATCH, 'continual-context-learning')
p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+')
p.add_argument('--n_batches', type=int, default=4)
p.add_argument('--picard_iters', default='0,1,2,3,4,6,8')
p.add_argument('--recall', action='store_true', help='only the second-order terms, on the [A, F, A] sequences of the recall '
               'probe, summed over the pairs (s in the first A, t in the second A) and over all pairs')
args = p.parse_args()

torch.set_float32_matmul_precision('highest')
device = torch.device('cuda')


def gram(fa, fb):
    # <g_(j,s), g'_(j,t)> for all the chunk pairs (s, t) of every sequence j, from the low-rank factors: fa, fb are lists over
    # the matrices of (D, X) (B, n, b, .), and <D_s^T X_s, D_t^T X_t> = sum((D_s D_t^T) * (X_s X_t^T)). returns (B, n, n)
    return sum((torch.einsum('jsao,jtbo->jstab', da, db) * torch.einsum('jsai,jtbi->jstab', xa, xb)).sum((-1, -2))
               for (da, xa), (db, xb) in zip(fa, fb))


def factors_of(m, x, y, first_order):
    # the TTT gradient of every chunk at W_0 as factors (D, X) (B, n, b, .) of the 9 matrices
    m.first_order = first_order
    _, fs = m.chunk_gradients(x, y)
    B, T = x.shape
    b = m.ttt_batch_size
    return [(d.reshape(B, T // b, b, -1), u.reshape(B, T // b, b, -1)) for f in fs for d, u in f]


data, itos = load_tokens(os.path.join(ROOT, 'data'), 'pycode')
for run in args.runs:
    r = json.load(open(os.path.join(ROOT, 'runs', run, 'results.json')))
    cfg = {**r['model'], 'source_offset': None, 'first_order': True} # (picard from the previous chunk, like test time)
    m = TTTPicard(ModelConfig(**cfg)).to(device)
    load_weights(m, os.path.join(ROOT, 'runs', run, 'model.pt'))
    m.eval()
    batches = Batches(data, cfg['seq_len'], 32, device, 69).fixed('val', args.n_batches, seed=1234)
    n = cfg['seq_len'] // cfg['ttt_batch_size']
    fast = [w for block in m.blocks[m.ttt_start:] for w in (block.ff_layer.lin_1.weight, block.ff_layer.lin_2.weight,
                                                           block.ff_layer.lin_3.weight)]
    out = {'run': run, 'arch': r['args']['arch']}
    if args.recall:
        # the kept and dropped terms on recall sequences: over the pairs (first copy of A -> second copy of A), where a
        # chunk writes and a later one reads, and over all the pairs s < t like below
        rb = recall_batches(Batches(data, cfg['seq_len'], 32, device, 69).val, args.n_batches, 32, device, seed=4321)
        b = cfg['ttt_batch_size']
        first = torch.arange(n, device=device) < 64 // b
        second = torch.arange(n, device=device) >= (64 + 128) // b
        masks = {'recall_pairs': (first[:, None] & second[None, :]).float(),
                 'all_pairs': torch.triu(torch.ones(n, n, device=device), diagonal=1)}
        for name, M in masks.items():
            vals = []
            for x, y in rb:
                f = factors_of(m, x, y, False)
                P = gram(f, [(d.detach(), u.detach()) for d, u in f]) # P[j, s, t] = g_s . sg(g_t)
                gk = torch.autograd.grad((P * M.T).sum() / x.shape[0], fast, retain_graph=True) # sum H_t g_s (read)
                gd = torch.autograd.grad((P * M).sum() / x.shape[0], fast) # sum H_s g_t (write)
                nk = torch.sqrt(sum((g**2).sum() for g in gk)).item()
                nd = torch.sqrt(sum((g**2).sum() for g in gd)).item()
                vals.append((nk, nd, (sum((a * c).sum() for a, c in zip(gk, gd)) / (nk * nd)).item()))
                del f, P, gk, gd
            nk, nd, c = [sum(v) / len(v) for v in zip(*vals)]
            out[name] = dict(kept_norm=nk, dropped_norm=nd, kept_dropped_cos=c)
            print(f"{run} recall sequences, {name}: kept |sum H_t g_s| {nk:.4g}, dropped |sum H_s g_t| {nd:.4g}, "
                  f"cosine {c:.3f}", flush=True)
        os.makedirs(os.path.join(ROOT, 'diagnostics'), exist_ok=True)
        with open(os.path.join(ROOT, 'diagnostics', run + '_recall.json'), 'w') as fh:
            json.dump(out, fh, indent=1)
        del m
        torch.cuda.empty_cache()
        continue

    # 1. picard iterations vs test-time TTT
    with torch.no_grad():
        ttt = sum(m(x, y)[1].item() for x, y in batches) / len(batches)
    out['ttt_loss'] = ttt
    out['picard_loss'] = {}
    for K in [int(k) for k in args.picard_iters.split(',')]:
        m.picard_iters = K
        out['picard_loss'][K] = sum(m.train_loss(x, y).item() for x, y in batches) / len(batches)
    # the parallel rule (K=1) with the steps of another sequence of the batch: what the steps give without the scored
    # sequence's own information (a model that games the proxy gets about as much from them as from its own)
    m.picard_iters = 1
    m.source_steps = lambda s: s[(torch.arange(s.shape[0], device=s.device) + 1) % s.shape[0]]
    out['picard_loss_other_seq'] = sum(m.train_loss(x, y).item() for x, y in batches) / len(batches)
    del m.source_steps
    print(f"{run}: test-time TTT loss {ttt:.4f}, picard " +
          ', '.join(f'K={K} {l:.4f}' for K, l in out['picard_loss'].items()) +
          f", K=1 with another sequence's steps {out['picard_loss_other_seq']:.4f}", flush=True)

    # 2. alignment of the chunk gradients at W_0
    same_by_dist, other, norms = torch.zeros(n - 1), 0, []
    for x, y in batches:
        f = [(d.detach(), u.detach()) for d, u in factors_of(m, x, y, True)] # (needs grad mode: autograd.grad inside)
        with torch.no_grad():
            P = gram(f, f) # (B, n, n)
            sq = torch.diagonal(P, dim1=1, dim2=2).clamp(min=1e-30) # (B, n) squared norms
            norms.append(torch.sqrt(sq).flatten())
            cos = P / torch.sqrt(sq[:, :, None] * sq[:, None, :])
            for dist in range(1, n):
                same_by_dist[dist - 1] += torch.diagonal(cos, offset=dist, dim1=1, dim2=2).mean().item() / len(batches)
            perm = (torch.arange(x.shape[0], device=device) + 1) % x.shape[0]
            Q = gram(f, [(d[perm], u[perm]) for d, u in f])
            other += (Q / torch.sqrt(sq[:, :, None] * sq[perm][:, None, :])).mean().item() / len(batches)
    norms = torch.cat(norms) # the norm of every chunk's inner gradient: the step is clipped where it is > 1
    out['grad_norm_median'], out['clipped_fraction'] = norms.median().item(), (norms > 1).float().mean().item()
    print(f"{run}: inner gradient norm median {out['grad_norm_median']:.3f}, clipped {out['clipped_fraction']:.1%}", flush=True)
    out['cos_same_by_distance'] = same_by_dist.tolist()
    out['cos_other_seq'] = other
    print(f"{run}: cos same sequence by distance 1..{n-1}: " + ' '.join(f'{c:.3f}' for c in same_by_dist) +
          f"; other sequence {other:.3f}", flush=True)

    # 3. the kept and the dropped second-order terms of first-order, summed over the pairs s < t, batch mean
    kept_dropped = []
    for x, y in batches:
        f = factors_of(m, x, y, False) # (differentiable: create_graph)
        fd = [(d.detach(), u.detach()) for d, u in f]
        P = gram(f, fd) # P[j, s, t] = g_s . sg(g_t)
        upper = torch.triu(torch.ones(n, n, device=device), diagonal=1) # s < t
        dropped = (P * upper).sum() / x.shape[0] # sum_{s<t} g_s . sg(g_t): its gradient is sum H_s g_t
        kept = (P * upper.T).sum() / x.shape[0] # sum_{s<t} g_t . sg(g_s) (P[j, t, s] with t > s): gradient sum H_t g_s
        gk = torch.autograd.grad(kept, fast, retain_graph=True)
        gd = torch.autograd.grad(dropped, fast)
        nk = torch.sqrt(sum((g**2).sum() for g in gk)).item()
        nd = torch.sqrt(sum((g**2).sum() for g in gd)).item()
        c = (sum((a * b).sum() for a, b in zip(gk, gd)) / (nk * nd)).item()
        kept_dropped.append((nk, nd, c))
        del f, fd, P, gk, gd
    nk, nd, c = [sum(v) / len(v) for v in zip(*kept_dropped)]
    out.update(kept_norm=nk, dropped_norm=nd, kept_dropped_cos=c)
    print(f"{run}: second-order terms on the fast weights: kept |sum H_t g_s| {nk:.4g}, dropped |sum H_s g_t| {nd:.4g}, "
          f"cosine {c:.3f}", flush=True)

    os.makedirs(os.path.join(ROOT, 'diagnostics'), exist_ok=True)
    with open(os.path.join(ROOT, 'diagnostics', run + '.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    del m
    torch.cuda.empty_cache()
