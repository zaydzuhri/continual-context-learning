# the language model of in-batch learning: architecture/layers.py's LM (full attention, no flex, so gradients of gradients
# work), with the MLPs of the top `plastic_blocks` blocks written out so that
# - pass 1 can record the inputs and outputs of every plastic matrix (to get the per-sequence gradients, see objective.py)
# - pass 2 can run them with weights given from outside: one set per sequence, or one per group of consecutive sequences
# plus eta: the consolidation step size, one learned positive scalar per plastic matrix (eta = exp(log_eta))
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from architecture.layers import LM

MATRICES = ('lin_1', 'lin_2', 'lin_3')


def matmul(u, w):
    # u (B, T, in) times w^T. w: (out, in) shared by all sequences, or (n, out, in): one per group of B/n consecutive
    # sequences (n = B: one per sequence)
    if w.dim() == 2:
        return u @ w.T
    n = w.shape[0]
    B, T, C = u.shape
    return (u.reshape(n, (B // n) * T, C) @ w.transpose(1, 2)).view(B, T, -1)


class InBatchLM(LM):
    def __init__(self, config, plastic_blocks=3, eta_init=0.1):
        super().__init__(config, use_flex=False)
        assert config.window_size == config.seq_len, 'in-batch learning uses full attention'
        self.plastic = list(range(config.layer_num - plastic_blocks, config.layer_num))
        self.log_eta = nn.Parameter(torch.full((plastic_blocks, 3), math.log(eta_init)))

    def eta(self):
        return self.log_eta.exp() # (plastic blocks, 3)

    def plastic_weights(self):
        # the plastic matrices: [(w_1, w_2, w_3) of every plastic block], (out, in) each
        return [tuple(getattr(self.blocks[i].ff_layer, m).weight for m in MATRICES) for i in self.plastic]

    def forward(self, idx, W=None, record=False):
        # logits (B, T, V). W: [(w_1, w_2, w_3) per plastic block], each (out, in) or (n, out, in) (see matmul); None: the
        # model's own. record: also return, per plastic block, the inputs u (of lin_1, lin_2), z (of lin_3) and the outputs
        # a1, a2, o of its matrices
        x = self.token_embedding_table(idx)
        rec = []
        for i, block in enumerate(self.blocks):
            a, _ = block.sa_heads(block.sa_norm(x))
            h = x + a
            u = block.ff_norm(h)
            if i in self.plastic:
                p = self.plastic.index(i)
                w1, w2, w3 = W[p] if W is not None else self.plastic_weights()[p]
                a1, a2 = matmul(u, w1), matmul(u, w2)
                z = block.ff_layer.silu(a1) * a2
                o = matmul(z, w3)
                if record:
                    rec.append({'u': u, 'z': z, 'a1': a1, 'a2': a2, 'o': o})
                x = h + o
            else:
                x = h + block.ff_layer(u)
        logits = self.lm_head(x)
        return (logits, rec) if record else logits


def seq_losses(logits, y):
    # l_j: the mean next-token loss of every sequence, (B,)
    return F.cross_entropy(logits.transpose(1, 2), y, reduction='none').mean(1)
