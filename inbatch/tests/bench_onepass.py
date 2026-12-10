# where the time of one-pass in-batch learning goes, against plain training (random tokens, one model size). prints the
# mean step time of: plain, plain as 2 micro-batches, onepass halves and in order at G = 2, 4, 8, and a profiler table
# of halves at G = 4 in the attention form. from the repo root:
#   SBATCH_OPTS="--gres=gpu:a100l:1 --time=0:30:00" bash scripts/submit.sh <<< "bench python -m inbatch.tests.bench_onepass --embed_size 768 --head_num 12 --layer_num 12"
import argparse
import time
import torch
from architecture.config import ModelConfig
from inbatch.model import InBatchLM
from inbatch.objective import onepass_loss

p = argparse.ArgumentParser()
p.add_argument('--embed_size', type=int, default=384)
p.add_argument('--head_num', type=int, default=6)
p.add_argument('--layer_num', type=int, default=6)
p.add_argument('--batch_size', type=int, default=64)
p.add_argument('--seq_len', type=int, default=256)
p.add_argument('--plastic_blocks', type=int, default=3)
a = p.parse_args()
dev = torch.device('cuda')
V = 32256
config = ModelConfig(vocab_size=V, seq_len=a.seq_len, embed_size=a.embed_size, head_num=a.head_num, layer_num=a.layer_num)
model = InBatchLM(config, plastic_blocks=a.plastic_blocks).to(dev)
model.compile_parts(exact=False)
amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16)
B, T = a.batch_size, a.seq_len
x, y = torch.randint(V, (B, T), device=dev), torch.randint(V, (B, T), device=dev)


def plain(micro=1):
    for xm, ym in zip(x.chunk(micro), y.chunk(micro)):
        with amp():
            l = model.losses(model(xm, hidden=True), ym)
        (l.sum() / B).backward()


def timed(f, n=20):
    for _ in range(5):
        model.zero_grad(set_to_none=True); f()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model.zero_grad(set_to_none=True); f()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def onepass(G, rounds, form='copies'):
    def f():
        with amp():
            onepass_loss(model, x, y, G, rounds=rounds, form=form)
    return f


print(f'{a.embed_size} x {a.layer_num}, batch {B} x {T}, top {a.plastic_blocks} MLPs plastic')
base = timed(plain)
print(f'plain: {base * 1000:.1f} ms')
print(f'plain, 2 micro-batches: {timed(lambda: plain(2)) / base:.2f}x, 8 micro-batches: {timed(lambda: plain(8)) / base:.2f}x')
for G in (2, 4, 8):
    print(f'G {G}: halves {timed(onepass(G, 2)) / base:.2f}x, in order {timed(onepass(G, None)) / base:.2f}x; '
          f'attention form: halves {timed(onepass(G, 2, "attention")) / base:.2f}x, in order {timed(onepass(G, None, "attention")) / base:.2f}x')
from torch.profiler import profile, ProfilerActivity
f = onepass(4, 2, 'attention')
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        model.zero_grad(set_to_none=True); f()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25))
