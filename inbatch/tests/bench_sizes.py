# step time and peak memory of the training step for several model sizes, on random tokens (no data needed), with bf16 +
# torch.compile + flash attention like inbatch/train.py. from the repo root, on the GPU to size for (e.g. an L40S, 48 GB):
#   python -m inbatch.tests.bench_sizes --vocab 32064 --batch_size 64 --seq_len 256
# prints, per size and configuration: s/step, peak GB, tokens/s, and the hours for 10 tokens per parameter (half of
# Chinchilla's 20, with all the parameters counted, embeddings included)
import time
import argparse
import torch
import torch._dynamo
from architecture.config import ModelConfig
from inbatch.model import InBatchLM, seq_losses
from inbatch.objective import inbatch_loss

p = argparse.ArgumentParser()
p.add_argument('--vocab', type=int, default=32064)
p.add_argument('--batch_size', type=int, default=64)
p.add_argument('--seq_len', type=int, default=256)
p.add_argument('--sizes', default='384x6,512x6,512x8,640x8,768x8', help='embed_size x layer_num, head size 64')
p.add_argument('--configs', default='plain,keys_mix,exact_G8,keys_mix_copies,exact_G8_copies')
p.add_argument('--steps', type=int, default=30)
p.add_argument('--fused_loss', action='store_true')
a = p.parse_args()

# form 'floor': every pass of the objective, without the step (pass 2 uses the unchanged weights): the cost that no faster
# step form can remove
import inbatch.model
_group_step = inbatch.model.group_step
CONFIGS = { # name: (objective, grad_mode, G choices, form[, extra inbatch_loss arguments])
    'plain': ('plain', None, [1], None),
    'keys_mix': ('inbatch', 'keys', [1, 2, 4, 8], 'attention'),
    'exact_G8': ('inbatch', 'exact', [8], 'attention'),
    'keys_mix_copies': ('inbatch', 'keys', [1, 2, 4, 8], 'copies'),
    'keys_mix_chunkwise': ('inbatch', 'keys', [1, 2, 4, 8], 'chunkwise'),
    'keys_G8_chunkwise': ('inbatch', 'keys', [8], 'chunkwise'),
    'exact_G8_chunkwise': ('inbatch', 'exact', [8], 'chunkwise'),
    'exact_G8_copies': ('inbatch', 'exact', [8], 'copies'),
    'keys_G8_attention': ('inbatch', 'keys', [8], 'attention'),
    'keys_G8_naive': ('inbatch', 'keys', [8], 'attention_naive'),
    'keys_G8_copies': ('inbatch', 'keys', [8], 'copies'),
    'keys_G8_floor': ('inbatch', 'keys', [8], 'floor'),
    'keys_G8_chunkwise_no_unrel': ('inbatch', 'keys', [8], 'chunkwise', {'w_unrel': 0}),
    'exact_G8_attention': ('inbatch', 'exact', [8], 'attention'),
    'exact_G8_naive': ('inbatch', 'exact', [8], 'attention_naive'),
    'exact_G8_floor': ('inbatch', 'exact', [8], 'floor'),
}
dev = torch.device('cuda')
print(torch.cuda.get_device_name(), f'batch {a.batch_size} x {a.seq_len} tokens, vocab {a.vocab}')
for size in a.sizes.split(','):
    d, L = map(int, size.split('x'))
    for name in a.configs.split(','):
        objective, mode, Gs, form, *extra = CONFIGS[name]
        extra = extra[0] if extra else {}
        inbatch.model.group_step = (lambda u, step: u @ step.w.T) if form == 'floor' else _group_step
        form = 'chunkwise' if form == 'floor' else form
        torch._dynamo.reset() # (a fresh compile for every model)
        torch.manual_seed(0)
        cfg = ModelConfig(vocab_size=a.vocab, seq_len=a.seq_len, embed_size=d, head_num=d // 64, layer_num=L, hidden_mult=4)
        model = InBatchLM(cfg).to(dev)
        model.fused_loss = a.fused_loss
        n_params = sum(q.numel() for q in model.parameters())
        model.set_exact(mode == 'exact')
        model.compile_parts(exact=mode == 'exact')
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for step in range(a.steps):
                x = torch.randint(a.vocab, (a.batch_size, a.seq_len), device=dev)
                y = torch.randint(a.vocab, (a.batch_size, a.seq_len), device=dev)
                G = Gs[step % len(Gs)]
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if objective == 'plain':
                        loss = model.losses(model(x, hidden=True), y).mean()
                    else:
                        loss, _ = inbatch_loss(model, x, y, G, grad_mode=mode, form=form, **extra)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                times.append(time.time() - t0)
            st = sorted(times[len(Gs) * 2:])[len(times[len(Gs) * 2:]) // 2] if len(Gs) == 1 else sum(times[8:]) / len(times[8:])
            tok_s = a.batch_size * a.seq_len / st
            hours = 10 * n_params / tok_s / 3600
            print(f'{size:6s} {n_params / 1e6:6.1f}M params ({(n_params - 2 * a.vocab * d) / 1e6:5.1f}M without embeddings) '
                  f'{name:26s} {st:.4f} s/step  peak {torch.cuda.max_memory_allocated() / 1e9:5.1f} GB  '
                  f'{tok_s / 1e3:7.0f}k tokens/s  {hours:5.2f} h for {10 * n_params / 1e6:.0f}M tokens', flush=True)
        except torch.OutOfMemoryError:
            print(f'{size:6s} {name:16s} out of memory', flush=True)
        del model, opt
        torch.cuda.empty_cache()
