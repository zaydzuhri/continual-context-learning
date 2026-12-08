# truncated / first-order training of TTT-E2E (V2 with meta_steps = 1, V5 with meta_steps = k; see docs/HANDOFF_ONE_STEP.md).
# test-time TTT is the same as TTTE2E, only the outer gradient changes: every meta_steps chunks the graph of the inner steps so
# far is cut, so the outer gradient goes back through at most meta_steps steps exactly, and treats the older ones as constants.
# meta_steps = 1 is first-order (= Reptile here): no gradients of gradients at all. meta_steps >= T / b is exactly TTTE2E.
# the outer gradient still goes through the kv cache across chunks (the attention to earlier chunks is not cut), only the
# dependence of the updates on W_0 is
import torch
from torch.nn import functional as F
from .ttt_e2e import TTTE2E


class TTTTruncated(TTTE2E):
    def __init__(self, config):
        super().__init__(config)
        self.meta_steps = config.meta_steps

    def cut(self, i, W_0, fast_weights):
        # before chunk i: every meta_steps chunks, W keeps its value, but for the outer gradient it becomes W_0 + a constant
        # (dW/dW_0 = 1, nothing goes back through the TTT steps before this point)
        if i % self.meta_steps == 0:
            return [[w0 + (w - w0).detach() for w0, w in zip(ws0, ws)] for ws0, ws in zip(W_0, fast_weights)]
        return fast_weights

    def train_loss(self, idx, targets):
        # TTTE2E.forward, with the cuts
        B, T = idx.shape
        b = self.ttt_batch_size
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        W_0 = self.init_fast_weights(B)
        fast_weights = W_0
        logits = []
        for i, t in enumerate(range(0, T, b)):
            fast_weights = self.cut(i, W_0, fast_weights)
            logits_t, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], targets[:, t:t+b], kv_cache, fast_weights)
            logits.append(logits_t)
        logits = torch.cat(logits, dim=1)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))
