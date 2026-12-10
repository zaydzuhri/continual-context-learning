# checks a claim about the three gradient modes, in float64 on a tiny model (cpu, seconds). to first order in the step size
# eta, the cross term is
#     L_cross ~ L_plain - (eta / B) sum_i <g_i, sum_{j group-mate of i} g_j>      (g_j: window j's gradient, plastic matrices)
# and its gradient beyond the plain loss's (the "meta-gradient") is -(eta / B) grad sum_{i != j} <g_i, g_j> in exact mode,
# while first_order gives exactly half of it, in the same direction (every window is both a reader and a writer of
# steps, so first_order's reading half, summed over all the windows, covers both sides of every pair). keys is in between.
# so as eta -> 0: |meta_exact| / |meta_first_order| -> 2 and their cosine -> 1. from the repo root:
#   python -m inbatch.tests.check_first_order
import math
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from architecture.config import ModelConfig
from inbatch.model import InBatchLM
from inbatch.objective import inbatch_loss

torch.set_default_dtype(torch.float64)
_math_only = sdpa_kernel([SDPBackend.MATH]) # (gradients of gradients need the plain attention kernel)
_math_only.__enter__()
torch.manual_seed(0)
B, G, T, V = 6, 3, 16, 11
for plastic_blocks in (1, 2):
    model = InBatchLM(ModelConfig(vocab_size=V, seq_len=T, embed_size=32, head_num=4, layer_num=2, hidden_mult=4),
                      plastic_blocks=plastic_blocks)
    x, y = torch.randint(V, (B, T)), torch.randint(V, (B, T))
    params = [p for n, p in model.named_parameters() if n != 'log_eta']
    grad = lambda loss: torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])
    g_plain = grad(inbatch_loss(model, x, y, G, grad_mode='first_order', w_plain=1, w_cross=0, w_unrel=0)[0])
    # the first-order prediction: -(eta / B) grad sum_{i != j same group} <g_i, g_j>, by autograd through the per-window
    # gradients
    l = torch.stack([inbatch_loss(model, x[i:i + 1], y[i:i + 1], 1, w_plain=1, w_cross=0, w_unrel=0)[0] for i in range(B)])
    ws = [w for ws in model.plastic_weights() for w in ws]
    gs = [torch.cat([g.flatten() for g in torch.autograd.grad(l[i], ws, create_graph=True)]) for i in range(B)]
    align = sum(gs[i] @ gs[j] for i in range(B) for j in range(B) if i != j and i // G == j // G)
    pred = -grad(align) / B # (per unit of eta)
    print(f'plastic blocks {plastic_blocks}')
    for eta in (1e-2, 1e-3, 1e-4, 1e-5):
        model.log_eta.data.fill_(math.log(eta))
        meta = {mode: (grad(inbatch_loss(model, x, y, G, grad_mode=mode, w_plain=0, w_cross=1, w_unrel=0)[0]) - g_plain) / eta
                for mode in ('first_order', 'keys', 'exact')}
        fo, ex = meta['first_order'], meta['exact']
        print(f'  eta {eta:.0e}: |exact| / |first_order| {ex.norm() / fo.norm():.4f}, cos(exact, first_order) '
              f'{F.cosine_similarity(ex, fo, 0):.6f}, |keys| / |first_order| {meta["keys"].norm() / fo.norm():.4f}, '
              f'cos(exact, prediction) {F.cosine_similarity(ex, pred, 0):.6f}, |exact| / |prediction| '
              f'{ex.norm() / pred.norm():.4f}')
