# prequential evaluation on a stream of files (dynamic evaluation, Krause et al. 2018): the model reads held-out files
# one after another, F_PER_STREAM files of N_WIN windows each (in the order of their positions in the file), and after
# every window takes one step on it (the deployment step, evaluate.py's). every window is scored before its own step, at
# the weights all the earlier steps of the stream made.
# the result, per step size (multiples of the model's eta): the mean change in loss against the model with no steps,
# for the first window of every file (only the damage of the earlier files' steps, or their help) and the later ones
# (also the gain from the same file's earlier windows). N_STREAMS streams run in parallel (one weight copy each).
#   python -m inbatch.stream_eval --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run> [--decays 1,0.9,0.8]
import os
import json
import argparse
import torch
from .data import FileData
from .model import InBatchLM
from .objective import consolidate, flat, per_block
from .evaluate import eval_files, windows, position_losses

N_STREAMS, F_PER_STREAM, N_WIN = 8, 16, 4
MULTS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)


def streams(files, seed):
    # N_STREAMS lists of F_PER_STREAM files (no file twice), each file as its first N_WIN windows by position
    gen = torch.Generator().manual_seed(seed)
    fs = [sorted(f['write'] + f['read'])[:N_WIN] for f in files if len(f['write']) + len(f['read']) >= N_WIN]
    order = torch.randperm(len(fs), generator=gen).tolist()
    assert len(order) >= N_STREAMS * F_PER_STREAM, len(order)
    return [[fs[order[s * F_PER_STREAM + i]] for i in range(F_PER_STREAM)] for s in range(N_STREAMS)]


@torch.no_grad()
def run_streams(model, fd, sts, T, norm, device, eta, decay=1.0):
    # the loss of every window (N_STREAMS, F_PER_STREAM, N_WIN), each scored before its own step. decay < 1: before every
    # step the fast weights move back toward the trained ones, W <- W0 + decay (W - W0) (fast weights that decay, as in
    # Hinton & Plaut 1987), so the damage of many steps stays bounded
    out = torch.zeros(N_STREAMS, F_PER_STREAM, N_WIN)
    W = None
    W0 = flat(model.plastic_weights())
    for f in range(F_PER_STREAM):
        for j in range(N_WIN):
            x, y = windows(fd, [st[f][j] for st in sts], T, device)
            out[:, f, j] = position_losses(model, x, y, W).mean(1).cpu()
            if eta is not None:
                if W is not None and decay < 1:
                    W = per_block([w0 + decay * (w - w0) for w, w0 in zip(flat(W), W0)], len(model.matrices))
                W = consolidate(model, x, y, 1, eta, norm, W=W)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    p.add_argument('--data_name', default='pycode_tok')
    p.add_argument('--out', default=None, help='default stream.json, or stream_decay.json with several decays')
    p.add_argument('--decays', default='1', help='comma separated: decays of the fast weights toward the trained ones '
                   'before every step (1: none); with more than one, written to stream_decay.json')
    a = p.parse_args()
    from architecture.config import ModelConfig
    with open(os.path.join(a.run_dir, 'config.json')) as f:
        saved = json.load(f)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fd = FileData(a.data_dir, a.data_name)
    model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=saved['args']['plastic_blocks'],
                      plastic_attention=saved['args'].get('plastic_attention', False),
                      unit_eta=saved['args'].get('unit_eta', False)).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run_dir, 'model.pt'), map_location=device))
    model.eval()
    T = saved['model']['seq_len']
    sts = streams(eval_files(fd, 'report', T, 1235), seed=7)
    base = run_streams(model, fd, sts, T, saved['args']['norm'], device, None)
    eta = model.eta().flatten().detach()
    decays = [float(v) for v in a.decays.split(',')]
    res = {'base': base.mean().item(), 'mults': {}} if len(decays) == 1 else {'base': base.mean().item(), 'decays': {}}
    for dec in decays:
        mults = {}
        for m in MULTS:
            d = run_streams(model, fd, sts, T, saved['args']['norm'], device, eta * m, dec) - base
            mults[m] = {'all': d.mean().item(), 'first': d[:, :, 0].mean().item(), 'later': d[:, :, 1:].mean().item(),
                        'by_file': d.mean((0, 2)).tolist()}
            print(f"decay {dec:g}, x{m:g}: all {d.mean().item():+.4f}, first windows {d[:, :, 0].mean().item():+.4f}, "
                  f"later windows {d[:, :, 1:].mean().item():+.4f}", flush=True)
        if len(decays) == 1:
            res['mults'] = mults
        else:
            res['decays'][dec] = mults
    out = a.out or ('stream_decay.json' if len(decays) > 1 else 'stream.json')
    with open(os.path.join(a.run_dir, out), 'w') as f:
        json.dump(res, f)
    print('base', res['base'], 'wrote', os.path.join(a.run_dir, out))
