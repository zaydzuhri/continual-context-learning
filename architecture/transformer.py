# the plain transformer of transformer_playground.ipynb / transformer_swa_playground.ipynb: full causal attention, or a sliding
# window with window_size. training goes through flex attention (compile the model for speed), generation through a kv cache
import torch
from torch.nn import functional as F
from .layers import LM


class Transformer(LM):
    def __init__(self, config):
        super().__init__(config, use_flex=True)

    def forward(self, idx, targets=None, kv_cache=None):
        # idx and targets are (B, T). with kv_cache (a list of (k, v) per block) only the new tokens are passed, and the cache is updated
        x = self.token_embedding_table(idx) # (B, T, C)
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if kv_cache is None else kv_cache[i])
            if kv_cache is not None:
                kv_cache[i] = cache
        logits = self.lm_head(x) # (B, T, V)
        if targets is None:
            return logits, None
        B, T, V = logits.shape
        logits = logits.view(B*T, V)
        return logits, F.cross_entropy(logits, targets.reshape(B*T))

    def train_loss(self, idx, targets):
        return self(idx, targets)[1]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        context = idx[:, -self.seq_len:]
        for _ in range(max_new_tokens):
            logits, _ = self(context, kv_cache=kv_cache)
            logits = logits[:, -1, :]
            if temperature > 0:
                idx_next = torch.multinomial(F.softmax(logits / temperature, dim=-1), num_samples=1)
            else:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            idx = torch.cat((idx, idx_next), dim=1)
            context = idx_next # with the kv cache only the new token has to go through
        return idx
