# analysis: what do the learned per-unit step sizes (InBatchLM unit_eta) look like? for every plastic matrix: eta, the
# spread of log a (per output unit) and log b (per input unit), and the least-squares slope of log b_j against log
# E[u_j^2] (the second moment of input feature j over the tokens of 256 held-out windows) and of log a_i against log
# E[d_i^2] (output gradient i). a diagonal K-FAC step (each side divided by its second moment) has slope -1; per-unit
# rates that have nothing to do with the feature scales have slope ~0. e.g.:
#   python -m inbatch.unit_scale_stats --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run>
import os
import json
import argparse
import torch
from .data import FileData
from .model import InBatchLM
from .objective import pass1
from .evaluate import eval_files, windows


@torch.no_grad()
def second_moments(model, fd, files, T, device, n_windows=256, batch=32):
    # per matrix: E[u_j^2] over tokens (inputs) and E[d_i^2] (output gradients)
    starts = [w for f in files for w in f['write']][:n_windows]
    acc = None
    for b0 in range(0, len(starts), batch):
        x, y = windows(fd, starts[b0:b0 + batch], T, device)
        _, _, _, U, D = pass1(model, x, y)
        cur = [((z.reshape(-1, z.shape[-1]).double() ** 2).sum(0), z.shape[0] * z.shape[1]) for z in list(U) + list(D)]
        acc = cur if acc is None else [(a[0] + c[0], a[1] + c[1]) for a, c in zip(acc, cur)]
    out = [s / n for s, n in acc]
    k = len(out) // 2
    return out[:k], out[k:]


def slope(y, x):
    # least squares slope of y against x
    x, y = x - x.mean(), y - y.mean()
    return ((x * y).sum() / (x * x).sum()).item()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    a = p.parse_args()
    from architecture.config import ModelConfig
    with open(os.path.join(a.run_dir, 'config.json')) as f:
        saved = json.load(f)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda')
    fd = FileData(a.data_dir, saved['args'].get('data_name', 'pycode_files'))
    model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=saved['args']['plastic_blocks'],
                      plastic_attention=saved['args'].get('plastic_attention', False),
                      unit_eta=saved['args'].get('unit_eta', False)).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run_dir, 'model.pt'), map_location=device))
    model.eval()
    assert model.unit_eta, 'a run trained with --unit_eta'
    T = saved['model']['seq_len']
    su, sd = second_moments(model, fd, eval_files(fd, 'tune', T, 1234), T, device)
    names, eta = model.matrix_names(), model.eta().flatten().tolist()
    rows = []
    print('matrix | eta | log a: std, min, max | log b: std, min, max | slope log b vs log E[u^2] | slope log a vs log E[d^2]')
    for k, nm in enumerate(names):
        la, lb = model.log_eta_out[k].detach().double(), model.log_eta_in[k].detach().double()
        r = {'name': nm, 'eta': eta[k], 'log_a': [la.std().item(), la.min().item(), la.max().item()],
             'log_b': [lb.std().item(), lb.min().item(), lb.max().item()],
             'slope_b_u': slope(lb, su[k].clamp_min(1e-30).log()), 'slope_a_d': slope(la, sd[k].clamp_min(1e-30).log())}
        rows.append(r)
        print(f"{nm} | {eta[k]:.3g} | {r['log_a'][0]:.2f} {r['log_a'][1]:+.2f} {r['log_a'][2]:+.2f} | "
              f"{r['log_b'][0]:.2f} {r['log_b'][1]:+.2f} {r['log_b'][2]:+.2f} | {r['slope_b_u']:+.2f} | {r['slope_a_d']:+.2f}")
    with open(os.path.join(a.run_dir, 'unit_scale_stats.json'), 'w') as f:
        json.dump(rows, f)
