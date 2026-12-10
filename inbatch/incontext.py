# how much of what in-context learning gives does one consolidation step give? (docs/IN_BATCH_LEARNING_ANALYSES.md,
# question 8). the same held-out files and windows as evaluate.py (report split). every read window (4 per file) is split
# into its first half (the prefix, H = T/2 tokens) and its second half (the target), which are contiguous text:
# - in context: the target scored after its prefix (the whole window), against the target scored alone
# - consolidated: one SGD step on the prefix alone (the model's step rule, one model per window), then the target scored
#   alone. and the damage: the second halves of 4 unrelated windows of the file, scored alone, after the step
# step sizes: multiples of the model's eta (absolute for plain models)
#   python -m inbatch.incontext --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run>
import os
import json
import argparse
import torch
from .data import FileData
from .model import InBatchLM
from .objective import consolidate
from .evaluate import eval_files, windows, position_losses
from .multistep import settings_of

MULTS = (0.125, 0.25, 0.5, 0.7, 1.0, 1.4, 2.0)
ABS_ETAS = (1e-4, 2e-4, 4e-4, 7e-4, 1e-3, 2e-3)


def run(model, fd, files, T, norm, device, settings, batch_windows=64):
    H = T // 2
    pairs = [(w, f['unrel'][:4]) for f in files if len(f['unrel']) >= 4 for w in f['read']]
    acc = {'alone': [], 'in_context': []}
    steps = {lab: {'same': [], 'unrel': []} for lab, _ in settings}
    for b0 in range(0, len(pairs), batch_windows):
        pb = pairs[b0:b0 + batch_windows]
        nb = len(pb)
        rx, ry = windows(fd, [w for w, _ in pb], T, device)          # (nb, T)
        ux, uy = windows(fd, [u for _, us in pb for u in us], T, device)
        ux, uy = ux[:, H:], uy[:, H:]                                  # (nb 4, H) unrelated texts
        tx, ty = rx[:, H:], ry[:, H:]                                  # (nb, H) targets
        px, py = rx[:, :H], ry[:, :H]                                  # (nb, H) prefixes
        l0 = position_losses(model, tx, ty).mean(1)
        acc['alone'] += l0.tolist()
        acc['in_context'] += position_losses(model, rx, ry)[:, H:].mean(1).tolist()
        l0u = position_losses(model, ux, uy).reshape(nb, -1).mean(1)
        for lab, eta in settings:
            W = consolidate(model, px, py, 1, eta, norm) # (nb, out, in): one model per window
            steps[lab]['same'] += (position_losses(model, tx, ty, W).mean(1) - l0).tolist()
            steps[lab]['unrel'] += (position_losses(model, ux, uy, W).reshape(nb, -1).mean(1) - l0u).tolist()
    mean = lambda v: sum(v) / len(v)
    out = {k: mean(v) for k, v in acc.items()}
    out['icl_gain'] = out['in_context'] - out['alone']
    out['n_windows'] = len(pairs)
    out['steps'] = {lab: {k: mean(v) for k, v in r.items()} for lab, r in steps.items()}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    p.add_argument('--data_name', default='pycode_tok')
    p.add_argument('--out', default='incontext.json')
    p.add_argument('--absolute', action='store_true', help='absolute step sizes (plain models)')
    a = p.parse_args()
    from architecture.config import ModelConfig
    with open(os.path.join(a.run_dir, 'config.json')) as f:
        saved = json.load(f)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fd = FileData(a.data_dir, a.data_name)
    model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=saved['args']['plastic_blocks'],
                      plastic_attention=saved['args'].get('plastic_attention', False)).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run_dir, 'model.pt'), map_location=device))
    model.eval()
    T = saved['model']['seq_len']
    files = eval_files(fd, 'report', T, 1235) # (evaluate.run_all's report seed)
    eta = model.eta().flatten().detach()
    settings = ([(f'abs{e:g}', torch.full_like(eta, e)) for e in ABS_ETAS] if a.absolute
                else [(f'x{m:g}', eta * m) for m in MULTS])
    res = run(model, fd, files, T, saved['args']['norm'], device, settings)
    with open(os.path.join(a.run_dir, a.out), 'w') as f:
        json.dump(res, f)
    print(f"{res['n_windows']} windows. target: alone {res['alone']:.4f}, after its prefix {res['in_context']:.4f}: "
          f"in-context gain {res['icl_gain']:+.4f}")
    for lab, r in res['steps'].items():
        print(f"  one step {lab}: same {r['same']:+.4f} ({r['same'] / res['icl_gain']:.0%} of in-context), unrel {r['unrel']:+.4f}")
