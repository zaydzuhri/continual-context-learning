# checks that the repo runs the same as the lm_playground notebooks: the models against the notebooks' model code
# (tests/reference/, float64 on the CPU and float32 on the GPU with the trained notebook checkpoints), the data against the
# old encoded copy, and a step of every architecture (time, memory). needs a GPU: run in a job (scripts/run_tests.sh)
import os
import sys
import math
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from architecture.layers import rope_angles
from architecture import ARCHITECTURES, TTT_ARCHITECTURES, ModelConfig, Transformer, TTTE2E
from data import load_tokens, Batches
from evaluation import load_weights

SCRATCH = os.environ['SCRATCH']
NOTEBOOK_MODELS = os.environ.get('NOTEBOOK_MODELS', os.path.expanduser('~/CODE/lm_playground/models'))
OLD_DATA = os.path.join(SCRATCH, 'lm_playground_meta_2026-12-07', 'data_pycode.pt') # (encoded by the old notebook code)
DATA_DIR = os.path.join(SCRATCH, 'continual-context-learning', 'data')
torch.set_float32_matmul_precision('highest')
cuda = torch.device('cuda')
failures = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.1e} (tol {tol:.0e})", flush=True)
    if not ok:
        failures.append(name)


def notebook(name, device, double=False):
    # the namespace of a notebook's model cell. double: without the notebook's casts to float32, for float64 checks
    src = open(os.path.join(ROOT, 'tests', 'reference', name + '.py')).read()
    if double:
        # (and the rope angles in float64, like the repo model below)
        for a, c in [('xq.float()', 'xq'), ('xk.float()', 'xk'), ('self._norm(x.float())', 'self._norm(x)'),
                     ('[: (dim // 2)].float() / dim', '[: (dim // 2)].double() / dim'), ('dtype=torch.float32)', 'dtype=torch.float64)')]:
            assert a in src
            src = src.replace(a, c)
    ns = {'torch': torch, 'nn': nn, 'F': F, 'math': math, 'flex_attention': flex_attention,
          'create_block_mask': create_block_mask, 'device': device}
    exec(src, ns)
    return ns


def copy_params(src, dst):
    dp = dict(dst.named_parameters())
    assert set(dp) == set(n for n, _ in src.named_parameters())
    with torch.no_grad():
        for k, p in src.named_parameters():
            dp[k].copy_(p)


def grads(m, loss):
    return dict(zip([k for k, _ in m.named_parameters()], torch.autograd.grad(loss, list(m.parameters()))))


def rel(ga, gb):
    return max(((ga[k] - gb[k]).abs().max() / (gb[k].abs().max() + 1e-30)).item() for k in gb)


# ---- data
data, itos = load_tokens(DATA_DIR, 'pycode')
old = torch.load(OLD_DATA)
check('pycode tokens = the old notebook encoding', float(not torch.equal(data, old['data'])), 0)
check('pycode vocab size = the old one (98)', abs(len(itos) - old['vocab_size']), 0)
print(f'     {len(data):,} tokens, vocab {len(itos)}: {"".join(itos[:-1])!r} + padding')
V = len(itos)
batches = Batches(data, 256, 8, cuda, seed=0)
x, y = batches.fixed('val', 1, seed=1234)[0]

# ---- TTT-E2E vs the notebook in float64 (small model, CPU): loss, gradients, generation
print('===== TTT-E2E vs ttt_e2e_playground.ipynb, float64')
nb = notebook('nb_ttt_e2e', torch.device('cpu'), double=True)
small = dict(vocab_size=11, seq_len=48, embed_size=16, head_num=2, layer_num=3, window_size=8, ttt_layer_num=2, ttt_batch_size=4)
torch.manual_seed(0)
repo = TTTE2E(ModelConfig(**small, hidden_mult=2)).double()
for block in repo.blocks:
    block.sa_heads.angles = rope_angles(block.sa_heads.head_size, block.sa_heads.angles.shape[0], dtype=torch.float64)
ref = nb['TransformerLM'](nb['TransformerConfig'](**small, hidden_mult=2)).double()
with torch.no_grad():
    for k, p in repo.named_parameters():
        p.add_(0.3 * torch.randn_like(p))
copy_params(repo, ref)
xi, yi = torch.randint(0, 11, (3, 48)), torch.randint(0, 11, (3, 48))
for lr in (1.0, 3.0):
    repo.ttt_lr = ref.ttt_lr = lr
    lr_, lf = repo(xi, yi)[1], ref(xi, yi)[1]
    check(f'ttt_lr {lr}: loss', abs(lr_ - lf).item(), 1e-12)
    check(f'ttt_lr {lr}: grads', rel(grads(repo, lr_), grads(ref, lf)), 1e-10)
    torch.manual_seed(3)
    g1 = repo.generate(xi[:, :21], 40)
    torch.manual_seed(3)
    g2 = ref.generate(xi[:, :21], 40)
    check(f'ttt_lr {lr}: sampled generation (40 tokens from a 21-token prompt)', float((g1 != g2).sum()), 0)

# ---- with the trained notebook checkpoints, float32 on the GPU
print('===== the notebook checkpoints, float32, GPU')
real = dict(vocab_size=V, seq_len=256, embed_size=256, head_num=4, layer_num=6)
# TTT-E2E
nb = notebook('nb_ttt_e2e', cuda)
repo = TTTE2E(ModelConfig(**real, window_size=32)).to(cuda)
ref = nb['TransformerLM'](nb['TransformerConfig'](**real, window_size=32, ttt_layer_num=3, ttt_batch_size=16)).to(cuda)
ckpt = os.path.join(NOTEBOOK_MODELS, 'TTTE2ETransformerLM_1mlp.pt')
load_weights(repo, ckpt)
load_weights(ref, ckpt)
lr_, lf = repo(x, y)[1], ref(x, y)[1]
print(f'     TTTE2ETransformerLM_1mlp.pt val loss: repo {lr_.item():.5f}, notebook {lf.item():.5f}')
check('TTT-E2E checkpoint: loss', abs(lr_ - lf).item(), 1e-5)
check('TTT-E2E checkpoint: grads', rel(grads(repo, lr_), grads(ref, lf)), 1e-3)
g1, g2 = repo.generate(x[:2, :40], 100, temperature=0), ref.generate(x[:2, :40], 100, temperature=0)
check('TTT-E2E checkpoint: greedy generation (100 tokens)', float((g1 != g2).sum()), 0)
print('     ' + repr(''.join(itos[i] for i in g1[0].tolist())))
for arch in sorted(TTT_ARCHITECTURES - {'ttt_e2e'}): # the variants are the same model at test time
    m = ARCHITECTURES[arch](ModelConfig(**real, window_size=32)).to(cuda)
    load_weights(m, ckpt)
    with torch.no_grad():
        check(f'{arch} with the checkpoint: test-time loss = TTT-E2E', abs(m(x, y)[1] - lr_).item(), 1e-6)
# the transformers (flex attention in training)
for name, window, ckpt in [('nb_transformer', None, 'TransformerLM.pt'), ('nb_transformer_swa', 32, 'SWATransformerLM.pt')]:
    nb = notebook(name, cuda)
    cfg = nb['TransformerConfig'](**real) if window is None else nb['TransformerConfig'](**real, window_size=window)
    ref = nb['TransformerLM'](cfg).to(cuda)
    repo = Transformer(ModelConfig(**real, window_size=window)).to(cuda)
    load_weights(ref, os.path.join(NOTEBOOK_MODELS, ckpt))
    load_weights(repo, os.path.join(NOTEBOOK_MODELS, ckpt))
    lr_, lf = repo(x, y)[1], ref(x, y)[1]
    print(f'     {ckpt} val loss: repo {lr_.item():.5f}, notebook {lf.item():.5f}')
    check(f'{ckpt}: loss', abs(lr_ - lf).item(), 1e-5)
    check(f'{ckpt}: grads', rel(grads(repo, lr_), grads(ref, lf)), 1e-3)
    with torch.no_grad():
        lc = torch.compile(repo)(x, y)[1]
        check(f'{ckpt}: compiled = eager', abs(lc - lr_).item(), 1e-4)
        for blk in repo.blocks:
            blk.sa_heads.use_flex = False
        check(f'{ckpt}: manual attention = flex attention', abs(repo(x, y)[1] - lr_).item(), 1e-4)
        for blk in repo.blocks:
            blk.sa_heads.use_flex = True
    # generation past seq_len, so the kv cache has to drop tokens
    g1, g2 = repo.generate(x[:2, :200], 100, temperature=0), ref.generate(x[:2, :200], 100, temperature=0)
    check(f'{ckpt}: greedy generation (100 tokens after a 200-token prompt)', float((g1 != g2).sum()), 0)
    if window == 32:
        # V0: the SWA transformer's weights in the TTT model, with the test-time learning rate at 0, = the SWA transformer
        m = TTTE2E(ModelConfig(**real, window_size=32, ttt_lr=0.0)).to(cuda)
        load_weights(m, os.path.join(NOTEBOOK_MODELS, ckpt))
        with torch.no_grad():
            check('SWA weights in TTTE2E at ttt_lr 0 = SWA transformer', abs(m(x, y)[1] - lr_).item(), 1e-5)

# ---- one training step of every architecture at the real size (batch 32): time and memory
print('===== one training step, batch 32')
xb, yb = Batches(data, 256, 32, cuda, seed=0).get('train')
for arch, kw in [('transformer', {}), ('transformer', dict(window_size=32)), ('ttt_e2e', {}), ('ttt_naive', {}),
                 ('ttt_truncated', {}), ('ttt_truncated', dict(meta_steps=4)), ('ttt_truncated_other_seq', {}),
                 ('ttt_one_step', {}), ('ttt_one_step', dict(first_order=False)), ('ttt_one_step_other_seq', {}),
                 ('ttt_parallel', {}), ('ttt_parallel', dict(first_order=False)), ('ttt_parallel_other_seq', {}),
                 ('ttt_picard', dict(picard_iters=2)), ('ttt_picard', dict(picard_iters=4)), ('ttt_picard_other_seq', {}),
                 ('ttt_parallel_mixed', dict(meta_steps=2)), ('ttt_parallel_mixed_other_seq', dict(meta_steps=2))]:
    kw = {'window_size': 32, **kw} if arch != 'transformer' else kw
    m = ARCHITECTURES[arch](ModelConfig(**real, **kw)).to(cuda)
    for i in range(3): # (the first step is slower)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        loss = m.train_loss(xb, yb)
        loss.backward()
        torch.cuda.synchronize()
        m.zero_grad(set_to_none=True)
    print(f'     {arch} {kw}: loss {loss.item():.4f}, {time.time() - t0:.3f}s/step, '
          f'peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
    del m, loss
    torch.cuda.empty_cache()

print('ALL OK' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)
