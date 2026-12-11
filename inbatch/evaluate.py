# the deployment protocol of in-batch learning (docs/IN_BATCH_LEARNING.md section 10): consolidate held-out text with one
# plain SGD step on the plastic matrices, then score other text that is no longer in context.
#   python -m inbatch.evaluate --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run>   (train.py calls run_all)
# for every held-out file (tune and report splits, separately):
# - write windows: up to 16, the text consolidated (the first n_A of them for n_A in 1, 2, 4, 8, 16)
# - read windows: 4 other windows of the same file, never in context: delta_same = loss after - loss before
# - package windows: 4 windows of other held-out files of the same directory (if there are any): delta_pkg
# - unrelated windows: 8 windows of held-out files of other directories: delta_unrel
# - identifier characters of the read windows, of identifiers that also occur in the write windows and are rare in the
#   train files (< 0.5% of them): delta_ident (the "specifics"). also delta_ident_shared: any identifier of the write windows
# every file's read windows are fixed across n_A (only the files with room for n_A write windows count at n_A).
# step sizes: eta x (0.25 ... 4) (the model's trained eta, per matrix) and absolute (0.003 ... 1, all matrices)
# composition (report split): chains of k files consolidated one after another (k = 1, 4, 16, 4 write windows each), then
# the read windows of every file of the chain, by how many steps ago it was consolidated, and the unrelated damage
import os
import json
import argparse
import torch
from torch.nn import functional as F
from .data import FileData, place_windows, IDENT
from .model import InBatchLM
from .objective import consolidate, group_grads, apply_step

N_A = (1, 2, 4, 8, 16)
N_READ, N_PKG, N_UNREL = 4, 4, 8
# the handoff's grids, refined to steps of sqrt(2) where the optima are
# (< 0.25: matching the small damage of the plain models on the token data)
MULTS = (0.03, 0.06, 0.09, 0.125, 0.18, 0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4)
# (> 1: well-trained character-level plain models; < 0.003: the plain models on the token data, where 0.003 already hurts)
ABS_ETAS = (1e-5, 3e-5, 1e-4, 2e-4, 4e-4, 7e-4, 0.001, 0.0014, 0.002, 0.003, 0.01, 0.03, 0.1, 0.14, 0.2, 0.3, 0.4, 0.57, 0.8,
            1.0, 1.4, 2.0, 2.8, 4.0)
CHAIN_K = (1, 4, 16)
N_CHAINS, CHAIN_N_A = 16, 4
RARE = 0.005


def eval_files(fd, split, T, seed):
    # the fixed windows of every file of the split (all positions are absolute token offsets)
    W = T + 1
    gen = torch.Generator().manual_seed(seed)
    held = torch.cat([fd.split['tune'], fd.split['report']]).tolist()
    own = fd.split[split].tolist()
    rare_max = RARE * fd.n_train_files
    out = []
    for f in own:
        L = fd.length[f].item()
        n_write = min(max(N_A), L // W - N_READ)
        if n_write < 1:
            continue
        s0 = fd.start[f].item()
        pos = (s0 + place_windows(n_write + N_READ, L, W, gen)).tolist()
        write, read = pos[:n_write], pos[n_write:]
        d = fd.files[f]['dir']
        mates = [g for g in held if g != f and fd.files[g]['dir'] == d and fd.length[g] >= W]
        others = [g for g in own if fd.files[g]['dir'] != d and fd.length[g] >= W]
        pick = lambda fs, n: [fs[i] for i in torch.randint(len(fs), (n,), generator=gen).tolist()]
        rand_window = lambda g: fd.start[g].item() + torch.randint(fd.length[g].item() - W + 1, (1,), generator=gen).item()
        pkg = [rand_window(g) for g in pick(mates, N_PKG)] if mates else []
        unrel = [rand_window(g) for g in [others[i] for i in torch.randperm(len(others), generator=gen)[:N_UNREL].tolist()]]
        # identifiers: spans in the file, as target indices of the read windows (target t of a window at s is token s+1+t)
        spans = fd.ident_spans(f)
        in_read = [[(max(a, s + 1) - (s + 1), min(b, s + T + 1) - (s + 1), nm) for a, b, nm in spans if a < s + T + 1 and b > s + 1]
                   for s in read]
        masks = {}
        for n in N_A:
            if n > n_write:
                break
            names = {nm for a, b, nm in spans if any(w <= a and b <= w + W for w in write[:n])}
            rare = {nm for nm in names if fd.train_file_count.get(nm, 0) < rare_max}
            m_rare, m_shared = torch.zeros(N_READ, T, dtype=torch.bool), torch.zeros(N_READ, T, dtype=torch.bool)
            for r in range(N_READ):
                for lo, hi, nm in in_read[r]:
                    if nm in names:
                        m_shared[r, lo:hi] = True
                        if nm in rare:
                            m_rare[r, lo:hi] = True
            masks[n] = (m_rare, m_shared)
        out.append({'file': f, 'path': fd.files[f]['path'], 'write': write, 'read': read, 'pkg': pkg, 'unrel': unrel,
                    'masks': masks})
    return out


def windows(fd, starts, T, device):
    idx = torch.tensor(starts)[:, None] + torch.arange(T + 1)
    w = fd.tokens[idx].long()
    return w[:, :-1].to(device), w[:, 1:].to(device)


@torch.no_grad()
def position_losses(model, x, y, W=None):
    logits = model(x, W=W)
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T), reduction='none').view(B, T)


def settings_of(model):
    eta = model.eta().flatten().detach()
    s = [(f'x{m:g}', eta * m) for m in MULTS]
    s += [(f'abs{e:g}', torch.full_like(eta, e)) for e in ABS_ETAS]
    return s


def single_step(model, fd, files, T, norm, device, batch_files=8):
    # delta_same / pkg / unrel / ident for every setting and n_A. per file sums, so they can be pooled or split later
    settings = settings_of(model)
    res = {lab: {} for lab, _ in settings}
    base = {'read': [], 'unrel': [], 'pkg': []}
    for n in N_A:
        fs = [f for f in files if len(f['write']) >= n]
        if not fs:
            continue
        acc = {lab: [] for lab, _ in settings}
        for b0 in range(0, len(fs), batch_files):
            fb = fs[b0:b0 + batch_files]
            nb = len(fb)
            xw, yw = windows(fd, [w for f in fb for w in f['write'][:n]], T, device)
            xr, yr = windows(fd, [w for f in fb for w in f['read']], T, device)
            xu, yu = windows(fd, [w for f in fb for w in f['unrel']], T, device)
            has_pkg = [bool(f['pkg']) for f in fb]
            xp, yp = windows(fd, [w for f in fb for w in (f['pkg'] if f['pkg'] else f['unrel'][:N_PKG])], T, device)
            l0r, l0u, l0p = (position_losses(model, xx, yy).view(nb, -1, T) for xx, yy in ((xr, yr), (xu, yu), (xp, yp)))
            if n == 1:
                base['read'] += l0r.mean((1, 2)).tolist()
                base['unrel'] += l0u.mean((1, 2)).tolist()
                base['pkg'] += [v for v, h in zip(l0p.mean((1, 2)).tolist(), has_pkg) if h]
            m_rare = torch.stack([f['masks'][n][0] for f in fb]).to(device)
            m_shared = torch.stack([f['masks'][n][1] for f in fb]).to(device)
            S = group_grads(model, xw, yw, n, norm) # per file, (nb, out, in), at the model's weights
            for lab, eta in settings:
                W = apply_step(model, S, eta)
                dr, du, dp = (position_losses(model, xx, yy, W).view(nb, -1, T) - l0
                              for (xx, yy), l0 in (((xr, yr), l0r), ((xu, yu), l0u), ((xp, yp), l0p)))
                for i, f in enumerate(fb):
                    acc[lab].append({'file': f['file'], 'same': dr[i].mean().item(), 'unrel': du[i].mean().item(),
                                     'pkg': dp[i].mean().item() if has_pkg[i] else None,
                                     'ident_sum': dr[i][m_rare[i]].sum().item(), 'ident_n': int(m_rare[i].sum()),
                                     'shared_sum': dr[i][m_shared[i]].sum().item(), 'shared_n': int(m_shared[i].sum()),
                                     'base_ident_sum': l0r[i][m_rare[i]].sum().item()})
        for lab, _ in settings:
            res[lab][n] = summarize(acc[lab])
    base = {k: sum(v) / len(v) for k, v in base.items() if v}
    return res, base


def summarize(per_file):
    mean = lambda v: sum(v) / len(v) if v else float('nan')
    pkg = [p['pkg'] for p in per_file if p['pkg'] is not None]
    n_id, n_sh = sum(p['ident_n'] for p in per_file), sum(p['shared_n'] for p in per_file)
    return {'same': mean([p['same'] for p in per_file]), 'unrel': mean([p['unrel'] for p in per_file]), 'pkg': mean(pkg),
            'ident': sum(p['ident_sum'] for p in per_file) / max(n_id, 1),
            'ident_shared': sum(p['shared_sum'] for p in per_file) / max(n_sh, 1),
            'base_ident': sum(p['base_ident_sum'] for p in per_file) / max(n_id, 1),
            'n_files': len(per_file), 'n_pkg_files': len(pkg), 'n_ident_chars': n_id, 'per_file': per_file}


def composition(model, fd, files, pool_files, T, norm, device, seed):
    # chains of k files, consolidated one after another at the current weights (CHAIN_N_A write windows each). returns, per
    # setting and k: delta on the read windows by steps ago (0 = the last one consolidated), and on unrelated windows (from
    # pool_files, another split, so never consolidated)
    gen = torch.Generator().manual_seed(seed)
    fs = [f for f in files if len(f['write']) >= CHAIN_N_A]
    unrel = [w for f in pool_files for w in f['unrel'][:2]][:32]
    xu, yu = windows(fd, unrel, T, device)
    l0u = position_losses(model, xu, yu).mean().item()
    # the same chains for every setting
    all_chains = {k: [[fs[i] for i in torch.randperm(len(fs), generator=gen)[:k].tolist()] for _ in range(N_CHAINS)]
                  for k in CHAIN_K if k <= len(fs)}
    out = {}
    for lab, eta in settings_of(model):
        out[lab] = {}
        for k, chains in all_chains.items():
            W = None
            for t in range(k):
                xw, yw = windows(fd, [w for c in chains for w in c[t]['write'][:CHAIN_N_A]], T, device)
                W = consolidate(model, xw, yw, CHAIN_N_A, eta, norm, W=W) # (N_CHAINS, out, in)
            by_ago = [[] for _ in range(k)]
            unrel_d = []
            for c, chain in enumerate(chains):
                Wc = [tuple(w[c:c+1] for w in ws) for ws in W]
                xr, yr = windows(fd, [w for f in chain for w in f['read']], T, device)
                d = (position_losses(model, xr, yr, Wc) - position_losses(model, xr, yr)).view(k, -1).mean(1)
                for t in range(k):
                    by_ago[k - 1 - t].append(d[t].item())
                unrel_d.append(position_losses(model, xu, yu, Wc).mean().item() - l0u)
            out[lab][k] = {'same_by_steps_ago': [sum(v) / len(v) for v in by_ago], 'unrel': sum(unrel_d) / len(unrel_d)}
    return out


def run_all(model, fd, T, norm, device, seed=1234):
    model.eval()
    res = {'norm': norm, 'eta': model.eta().flatten().tolist()}
    files = {s: eval_files(fd, s, T, seed + i) for i, s in enumerate(('tune', 'report'))}
    for s in ('tune', 'report'):
        res[s], res[f'base_{s}'] = single_step(model, fd, files[s], T, norm, device)
    res['composition'] = composition(model, fd, files['report'], files['tune'], T, norm, device, seed)
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    p.add_argument('--out', default='eval.json')
    p.add_argument('--data_name', default=None, help="default: the run's training data")
    p.add_argument('--plastic_blocks', type=int, default=None, help="default: the run's. another number only for plain "
                   "models (their step sizes aren't trained: the absolute grid)")
    p.add_argument('--plastic_attention', action='store_true', help="also the attention projections plastic (default: the "
                   "run's). only for plain models, like --plastic_blocks")
    a = p.parse_args()
    from architecture.config import ModelConfig
    with open(os.path.join(a.run_dir, 'config.json')) as f:
        saved = json.load(f)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fd = FileData(a.data_dir, a.data_name or saved['args'].get('data_name', 'pycode_files'))
    run_attention = saved['args'].get('plastic_attention', False)
    model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=a.plastic_blocks or saved['args']['plastic_blocks'],
                      plastic_attention=a.plastic_attention or run_attention,
                      unit_eta=saved['args'].get('unit_eta', False)).to(device)
    state = torch.load(os.path.join(a.run_dir, 'model.pt'), map_location=device)
    if (a.plastic_blocks and a.plastic_blocks != saved['args']['plastic_blocks']) or (a.plastic_attention and not run_attention):
        assert saved['args']['objective'] == 'plain', 'other plastic matrices: only for plain models'
        del state['log_eta']
    model.load_state_dict(state, strict='log_eta' in state)
    res = run_all(model, fd, saved['model']['seq_len'], saved['args']['norm'], device)
    with open(os.path.join(a.run_dir, a.out), 'w') as f:
        json.dump(res, f)
    print('wrote', os.path.join(a.run_dir, a.out))
