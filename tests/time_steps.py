# time and peak memory of one training step (batch 32, the real model size) of the architectures given on the command line,
# each as arch[:key=value,...], e.g.: python tests/time_steps.py ttt_parallel ttt_picard:picard_iters=2 ttt_e2e
# (window 32 for every TTT model). needs a GPU, run in a job
import os
import sys
import time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from architecture import ARCHITECTURES, ModelConfig
from data import load_tokens, Batches

torch.set_float32_matmul_precision('highest')
cuda = torch.device('cuda')
data, chars = load_tokens(os.path.join(os.environ['SCRATCH'], 'continual-context-learning', 'data'), 'pycode')
xb, yb = Batches(data, 256, 32, cuda, seed=0).get('train')
for spec in sys.argv[1:]:
    arch, _, rest = spec.partition(':')
    kw = {k: eval(v) for k, v in (kv.split('=') for kv in rest.split(',') if kv)}
    if arch != 'transformer':
        kw = {'window_size': 32, **kw}
    torch.manual_seed(0)
    m = ARCHITECTURES[arch](ModelConfig(vocab_size=len(chars), **kw)).to(cuda)
    for i in range(3): # (the first step is slower)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        loss = m.train_loss(xb, yb)
        loss.backward()
        torch.cuda.synchronize()
        m.zero_grad(set_to_none=True)
    print(f'{arch} {kw}: loss {loss.item():.4f}, {time.time() - t0:.3f}s/step, '
          f'peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB on {torch.cuda.get_device_name()}', flush=True)
    del m, loss
    torch.cuda.empty_cache()
