# test-time consolidation with several SGD steps on the same text (docs/IN_BATCH_LEARNING_ANALYSES.md, question 8).
# the in-batch models are trained for ONE step. here the step is repeated K times on the same write windows, each time at
# the weights the previous steps reached (plain SGD on the plastic matrices, the same rule as evaluate.py's step)
#   python -m inbatch.multistep --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run>
# the same held-out files and windows as evaluate.py (so K = 1 matches eval.json). for every file, after K = 1, 2, 4, ...
# steps on its first n_A write windows (n_A = 1 and 4), the change in loss on
# - write: the write windows themselves (how well the text that was stepped on is memorized)
# - same: the 4 read windows of the same file, never in context
# - ident: the rare identifiers of the read windows that also occur in the write windows
# - unrel: 8 windows of unrelated files (the damage)
# per-step sizes: m x eta (the model's eta, per matrix) for models with trained step sizes, absolute for plain models
import os
import json
import time
import argparse
import torch
from .data import FileData
from .model import InBatchLM
from .objective import consolidate
from .evaluate import eval_files, windows, position_losses

CHECK = (1, 2, 4, 8, 16, 32)
MULTS = (0.0625, 0.125, 0.25, 0.5, 1.0)
ABS_ETAS = (1e-4, 2e-4, 4e-4, 1e-3, 2e-3)


def settings_of(model, absolute):
    eta = model.eta().flatten().detach()
    if absolute:
        return [(f'abs{e:g}', torch.full_like(eta, e)) for e in ABS_ETAS]
    return [(f'x{m:g}', eta * m) for m in MULTS]


def trajectories(model, fd, files, T, n, settings, norm, device, batch_files, check=CHECK, sequential=False):
    # per setting and K: one record per file (the deltas after K steps). sequential: every step is on one write window,
    # in order (window k mod n_A at step k), instead of on the summed gradients of all n_A windows
    fs = [f for f in files if len(f['write']) >= n]
    out = {lab: {k: [] for k in check} for lab, _ in settings}
    base = []
    for b0 in range(0, len(fs), batch_files):
        fb = fs[b0:b0 + batch_files]
        nb = len(fb)
        sets = {'write': windows(fd, [w for f in fb for w in f['write'][:n]], T, device),
                'read': windows(fd, [w for f in fb for w in f['read']], T, device),
                'unrel': windows(fd, [w for f in fb for w in f['unrel']], T, device)}
        l0 = {s: position_losses(model, x, y).view(nb, -1, T) for s, (x, y) in sets.items()}
        m_rare = torch.stack([f['masks'][n][0] for f in fb]).to(device)
        base += [{s: l0[s][i].mean().item() for s in sets} for i in range(nb)]
        xw, yw = sets['write']
        for lab, eta in settings:
            W = None
            for k in range(1, max(check) + 1):
                if sequential: # (the write windows are file by file: window i of every file is xw[i::n])
                    i = (k - 1) % n
                    W = consolidate(model, xw[i::n], yw[i::n], 1, eta, norm, W=W)
                else:
                    W = consolidate(model, xw, yw, n, eta, norm, W=W) # (nb, out, in) per matrix: one model per file
                if k not in check:
                    continue
                d = {s: position_losses(model, x, y, W).view(nb, -1, T) - l0[s] for s, (x, y) in sets.items()}
                for i, f in enumerate(fb):
                    out[lab][k].append({'file': f['file'], 'write': d['write'][i].mean().item(),
                                        'same': d['read'][i].mean().item(), 'unrel': d['unrel'][i].mean().item(),
                                        'ident_sum': d['read'][i][m_rare[i]].sum().item(), 'ident_n': int(m_rare[i].sum())})
    return out, base


def summarize(per_file):
    mean = lambda v: sum(v) / len(v) if v else float('nan')
    n_id = sum(p['ident_n'] for p in per_file)
    return {'write': mean([p['write'] for p in per_file]), 'same': mean([p['same'] for p in per_file]),
            'unrel': mean([p['unrel'] for p in per_file]),
            'ident': sum(p['ident_sum'] for p in per_file) / max(n_id, 1), 'n_files': len(per_file),
            'per_file': [{k: p[k] for k in ('file', 'write', 'same', 'unrel')} for p in per_file]}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    p.add_argument('--data_name', default='pycode_tok', help='the held-out files (all token runs share them)')
    p.add_argument('--out', default='multistep.json')
    p.add_argument('--split', default='report')
    p.add_argument('--n_A', default='1,4')
    p.add_argument('--absolute', action='store_true', help='absolute step sizes (plain models, whose eta is not trained)')
    p.add_argument('--max_files', type=int, default=None, help='for a quick test')
    p.add_argument('--sequential', action='store_true', help='one step per write window, in order (K = n_A x passes)')
    a = p.parse_args()
    from architecture.config import ModelConfig
    with open(os.path.join(a.run_dir, 'config.json')) as f:
        saved = json.load(f)
    torch.set_float32_matmul_precision('high') # (tf32: the evaluation's many steps; evaluate.py uses 'highest')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fd = FileData(a.data_dir, a.data_name)
    model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=saved['args']['plastic_blocks'],
                      plastic_attention=saved['args'].get('plastic_attention', False)).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run_dir, 'model.pt'), map_location=device))
    model.eval()
    T, norm = saved['model']['seq_len'], saved['args']['norm']
    files = eval_files(fd, a.split, T, 1234 + (1 if a.split == 'report' else 0)) # (evaluate.run_all's seeds)
    if a.max_files:
        files = files[:a.max_files]
    res = {'eta': model.eta().flatten().tolist(), 'sequential': a.sequential}
    for n in [int(v) for v in a.n_A.split(',')]:
        t0 = time.time()
        check = tuple(n * q for q in (1, 2, 4, 8)) if a.sequential else CHECK
        traj, base = trajectories(model, fd, files, T, n, settings_of(model, a.absolute), norm, device,
                                  batch_files=max(32 // n, 4), check=check, sequential=a.sequential)
        res[n] = {lab: {k: summarize(v) for k, v in by_k.items()} for lab, by_k in traj.items()}
        res[f'base_{n}'] = {s: sum(b[s] for b in base) / len(base) for s in base[0]}
        print(f'n_A {n}: {time.time() - t0:.0f}s', flush=True)
        for lab in res[n]:
            print(f'  {lab}: ' + ', '.join(f"K{k} w {r['write']:+.3f} s {r['same']:+.4f} u {r['unrel']:+.4f}"
                                           for k, r in res[n][lab].items()), flush=True)
    with open(os.path.join(a.run_dir, a.out), 'w') as f:
        json.dump(res, f)
    print('wrote', os.path.join(a.run_dir, a.out))
