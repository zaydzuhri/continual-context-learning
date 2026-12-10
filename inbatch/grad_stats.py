# gradient geometry of trained models on held-out groups: does in-batch training change how the per-sequence gradients of the
# plastic matrices line up, within a file and across files?
#   python -m inbatch.grad_stats <run dir> ...   (writes grad_stats.json into each run dir and prints a table)
# per plastic matrix and over all of them: cos(g_i, g_j) for i != j in the same file / in different files, the gradient norm,
# and the first-order gain of a step on the group-mates, -<g_i, sum_j g_j>, per unit eta (same file vs other file)
import os
import sys
import json
import torch
from inbatch.data import FileData, GroupSampler
from inbatch.model import InBatchLM
from inbatch.objective import plastic_grads


@torch.no_grad()
def stats(model, fd, T, device, G=4, n_batches=16, seed=999):
    out = {}
    for split in ('tune', 'report'):
        sampler = GroupSampler(fd, split, T, 32, 'file', (G,), seed, device)
        acc = {}
        for _ in range(n_batches):
            x, y, _ = sampler.get()
            _, l, gs = plastic_grads(model, x, y, grad_mode='first_order')
            B = x.shape[0]
            group = torch.arange(B, device=device) // G
            same = (group[:, None] == group[None, :]) & ~torch.eye(B, dtype=torch.bool, device=device)
            other = group[:, None] != group[None, :]
            mats = {f'm{m}': [g] for m, g in enumerate(gs)}
            mats['all'] = gs
            for name, gl in mats.items():
                gram = sum(g.flatten(1).double() @ g.flatten(1).double().T for g in gl)
                n = gram.diag().sqrt()
                cos = gram / (n[:, None] * n[None, :])
                # first-order gain on i of a step on its G-1 group-mates (sum normalization), per unit eta
                gain_same = (gram * same).sum(1) / (G - 1)
                gain_other = (gram * other).sum(1) / other.sum(1)
                for k, v in (('cos_same', cos[same].mean()), ('cos_other', cos[other].mean()), ('norm', n.mean()),
                             ('dot_same', gain_same.mean()), ('dot_other', gain_other.mean())):
                    acc.setdefault(name, {}).setdefault(k, []).append(v.item())
        out[split] = {name: {k: sum(v) / len(v) for k, v in d.items()} for name, d in acc.items()}
    return out


if __name__ == '__main__':
    from architecture.config import ModelConfig
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fd = FileData(os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
    for d in sys.argv[1:]:
        saved = json.load(open(os.path.join(d, 'config.json')))
        model = InBatchLM(ModelConfig(**saved['model']), plastic_blocks=saved['args']['plastic_blocks'],
                          plastic_attention=saved['args'].get('plastic_attention', False)).to(device)
        model.load_state_dict(torch.load(os.path.join(d, 'model.pt'), map_location=device))
        model.eval()
        res = stats(model, fd, saved['model']['seq_len'], device)
        json.dump(res, open(os.path.join(d, 'grad_stats.json'), 'w'))
        a = res['report']['all']
        print(f"{os.path.basename(d.rstrip('/'))}: cos same {a['cos_same']:.4f} other {a['cos_other']:.4f} | norm {a['norm']:.3f} | "
              f"<g_i, g_j> same {a['dot_same']:.4f} other {a['dot_other']:.5f}", flush=True)
