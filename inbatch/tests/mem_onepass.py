# memory of onepass_loss over training steps (random tokens): does it grow from step to step? from the repo root:
#   bash scripts/submit.sh <<< "mem python -m inbatch.tests.mem_onepass"
import torch
from architecture.config import ModelConfig
from inbatch.model import InBatchLM
from inbatch.objective import onepass_loss

dev = torch.device('cuda')
V, B, T = 32256, 64, 256
model = InBatchLM(ModelConfig(vocab_size=V, seq_len=T, embed_size=384, head_num=6, layer_num=6), plastic_blocks=3).to(dev)
model.compile_parts(exact=False)
for form in ('copies', 'attention'):
    for G, rounds in ((8, 2), (2, 2), (8, None)):
        torch.cuda.reset_peak_memory_stats()
        mem = []
        for step in range(6):
            x, y = torch.randint(V, (B, T), device=dev), torch.randint(V, (B, T), device=dev)
            model.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                onepass_loss(model, x, y, G, rounds=rounds, form=form)
            torch.cuda.synchronize()
            mem.append(f'{torch.cuda.memory_allocated() / 1e9:.2f}/{torch.cuda.max_memory_allocated() / 1e9:.1f}')
        print(f'{form}, G {G}, rounds {rounds}: allocated/peak GB after each step: {" ".join(mem)}', flush=True)
