# evaluation shared by train.py and eval_checkpoint.py: loss per position on fixed validation batches, with test-time TTT
# (for the TTT models also with other test-time learning rates: 0 = TTT off, 0.5x and 2x the trained one), and a recall probe
import torch
from torch.nn import functional as F
from architecture import TTT_ARCHITECTURES


def load_weights(model, path):
    # a state dict saved by train.py or by the notebooks. the compiled notebooks save the keys as _orig_mod.<name> and have other
    # buffers (masks, rope) than this repo, so only the parameters are loaded. a transformer checkpoint loads into a TTT model
    sd = torch.load(path, map_location='cpu')
    sd = {k.removeprefix('_orig_mod.'): v for k, v in sd.items()}
    params = dict(model.named_parameters())
    missing = set(params) - set(sd)
    assert not missing, f'{path} has no {sorted(missing)}'
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(sd[k])


@torch.no_grad()
def loss_per_position(forward, batches):
    # forward(x, y) -> (logits (B*T, V), loss). returns the mean loss at every position (T,)
    tot = 0
    for x, y in batches:
        logits, _ = forward(x, y)
        tot = tot + F.cross_entropy(logits.float(), y.reshape(-1), reduction='none').view(y.shape).mean(0)
    return tot / len(batches)


def recall_batches(val, n, batch_size, device, seed, size=64, gap=128):
    # sequences [A, F, A] of 64 + 128 + 64 tokens from the validation text: a passage A, other text F, then A again. the second
    # A is 192 tokens after the first, more than the attention of a 6-layer SWA-32 model can reach (6 * 31 = 186 tokens), so
    # only memory beyond the attention (TTT, or full attention) can make it easier than the first one
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ia = torch.randint(len(val) - size - 1, (batch_size,), generator=gen)
        if_ = torch.randint(len(val) - gap, (batch_size,), generator=gen)
        s = torch.stack([torch.cat((val[a:a+size], val[f:f+gap], val[a:a+size+1])) for a, f in zip(ia, if_)]) # (B, 257)
        out.append((s[:, :-1].to(device), s[:, 1:].to(device)))
    return out


def recall_summary(per_position, size=64, gap=128):
    # the loss on A the first time (positions 0..size-2: predicting A[1:] from A) and the second time (the same targets)
    first = per_position[:size - 1].mean().item()
    second = per_position[size + gap:2 * size + gap - 1].mean().item()
    return {'recall_first': first, 'recall_second': second, 'recall_gain': first - second}


def summarize(per_position, block=16):
    T = per_position.shape[0]
    return {'loss': per_position.mean().item(),
            'last_quarter': per_position[T - T // 4:].mean().item(), # the end of the sequences, where long context matters most
            'blocks': [round(v, 4) for v in per_position.view(-1, block).mean(1).tolist()], # mean loss per block of 16 positions
            'per_position': [round(v, 4) for v in per_position.tolist()]}


def evaluate_model(model, arch, batches, recall=None, forward=None, ttt_lr_mults=(1.0, 0.0, 0.5, 2.0), recall_gap=128):
    # returns {setting: summary}. setting 'main' is the model as trained (for TTT: the trained test-time learning rate),
    # for the TTT models also 'ttt_off' (test-time learning rate 0) and 'ttt_lr_x<m>' (m times the trained one).
    # recall: batches from recall_batches (with recall_gap), adds recall_first / recall_second / recall_gain to every setting
    forward = model if forward is None else forward # (not `or`: a compiled module has no truth value)
    def run():
        r = summarize(loss_per_position(forward, batches))
        if recall is not None:
            r.update(recall_summary(loss_per_position(forward, recall), gap=recall_gap))
        return r
    if arch not in TTT_ARCHITECTURES:
        return {'main': run()}
    results = {}
    lr = model.ttt_lr
    for m in ttt_lr_mults:
        name = 'main' if m == 1 else 'ttt_off' if m == 0 else f'ttt_lr_x{m:g}'
        model.ttt_lr = m * lr
        results[name] = run()
        results[name]['ttt_lr'] = m * lr
    model.ttt_lr = lr
    return results
