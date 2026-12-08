# TTT-E2E (End-to-End Test-Time Training for Long Context, Tandon et al. 2025, https://arxiv.org/abs/2512.23675), exactly the
# model of ttt_e2e_playground.ipynb (models/TTTE2ETransformerLM_1mlp.pt): sliding-window attention, and the MLPs of the last
# ttt_layer_num blocks keep training at test time with next-token prediction on the context, one gradient step per mini-batch
# of ttt_batch_size tokens. training backprops through all the steps of the inner loop (gradients of gradients).
# differences from the paper: one MLP per TTT block (the paper adds a second, frozen one), and the small sizes of the notebook.
# the variants of the outer loop are in their own files (ttt_naive, ttt_truncated, ttt_one_step, ...), this one stays as is
import torch
from torch.nn import functional as F
from .layers import LM


class TTTE2E(LM):
    def __init__(self, config):
        super().__init__(config)
        self.ttt_batch_size = config.ttt_batch_size
        self.ttt_lr = config.ttt_lr
        # only the last ttt_layer_num blocks are updated during TTT, this is the first one of them
        self.ttt_start = config.layer_num - config.ttt_layer_num
        # the attention has to cover the tokens of a mini-batch, since TTT only learns them after the mini-batch is over
        assert config.ttt_batch_size <= config.window_size

    def init_fast_weights(self, B):
        # the weights W that TTT updates (called fast weights): the 3 weight matrices of the MLP (ff_layer) of each TTT block
        # every sequence starts from the same W_0, which are just the normal parameters of ff_layer (trained by the outer loop)
        # but then every sequence updates them in its own way, so each sequence gets its own copy: (B, out, in)
        mlps = [block.ff_layer for block in self.blocks[self.ttt_start:]]
        return [[lin.weight.repeat(B, 1, 1) for lin in (mlp.lin_1, mlp.lin_2, mlp.lin_3)] for mlp in mlps]

    def predict(self, idx, kv_cache, fast_weights):
        # the forward pass of the normal transformer, except that the TTT blocks use the fast weights
        # idx (B, T), kv_cache: list of (k, v) per block
        x = self.token_embedding_table(idx) # (B, T, C)
        new_kv_cache = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, kv_cache[i], fast_weights[i - self.ttt_start] if i >= self.ttt_start else None)
            new_kv_cache.append(cache)
        return self.lm_head(x), new_kv_cache # (B, T, V)

    def ttt_step(self, idx, targets, kv_cache, fast_weights):
        # one step of the inner loop, on one mini-batch of b tokens: idx and targets are both (B, b)
        # first predict the tokens of the mini-batch with the current fast weights W_{i-1}
        def loss_fn(fast_weights):
            logits, new_kv_cache = self.predict(idx, kv_cache, fast_weights)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').mean(dim=1) # (B,) one loss per sequence
            # the loss of a sequence only depends on its own copy of W, so the gradient of the sum gives each copy its own gradient
            return loss.sum(), (logits, new_kv_cache)
        # then a step of gradient descent on that loss: W_i = W_{i-1} - lr * gradient
        # torch.func.grad gives the gradient as a normal differentiable function of W_{i-1} and all the other parameters,
        # so in training loss.backward() can go through this step too (gradients of gradients). it also works inside torch.no_grad()
        grads, (logits, kv_cache) = torch.func.grad(loss_fn, has_aux=True)(fast_weights)
        # clip the gradient of each sequence to a norm of 1. this is not in the paper but the official code does it,
        # and without it the inner loop blows up here (with a learning rate of 1)
        norm = torch.sqrt(sum(torch.linalg.vector_norm(g, dim=(1, 2))**2 for gs in grads for g in gs)) # (B,)
        lr = (self.ttt_lr / norm.clamp(min=1)).view(-1, 1, 1) # (B,1,1) learning rate of each sequence, with the clipping folded in
        fast_weights = [[w - lr * g for w, g in zip(ws, gs)] for ws, gs in zip(fast_weights, grads)]
        return logits, kv_cache, fast_weights

    def forward(self, idx, targets):
        # test-time TTT, and the training loss of TTT-E2E. idx and targets are both (B, T)
        B, T = idx.shape
        b = self.ttt_batch_size
        assert T % b == 0
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # inner loop: go through the sequence one mini-batch of b tokens at a time
        # every mini-batch is predicted with the weights that were trained on all the mini-batches before it
        logits = []
        for t in range(0, T, b):
            logits_t, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], targets[:, t:t+b], kv_cache, fast_weights)
            logits.append(logits_t)
        logits = torch.cat(logits, dim=1) # (B, T, V)
        # every token was predicted before TTT trained on it, so this loss is the test loss of TTT
        # and it's also our training loss (outer loop), which is what makes it end-to-end
        logits = logits.view(B*T, -1)
        return logits, F.cross_entropy(logits, targets.reshape(B*T))

    def train_loss(self, idx, targets):
        return self(idx, targets)[1]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        B, T = idx.shape
        b = self.ttt_batch_size
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # t is the number of tokens that TTT has trained on. these tokens are in the fast weights and in the kv cache
        t = 0
        for _ in range(max_new_tokens):
            # TTT: take a gradient step whenever there is a full mini-batch of b new tokens (plus the token after each one as its
            # target). the first time this goes through the prompt, after that it happens every time we have decoded b more tokens
            while t + b < idx.shape[1]:
                _, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], idx[:, t+1:t+b+1], kv_cache, fast_weights)
                t += b
            # only the tokens that are not in the kv cache have to go through
            logits, _ = self.predict(idx[:, t:], kv_cache, fast_weights)
            logits = logits[:, -1, :] # (B, V)
            if temperature > 0:
                idx_next = torch.multinomial(F.softmax(logits / temperature, dim=-1), num_samples=1)
            else:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
