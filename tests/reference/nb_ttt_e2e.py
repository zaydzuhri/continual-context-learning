# the model code of lm_playground/ttt_e2e_playground.ipynb (its model cell, copied as is), the reference the repo is checked against
# needs torch, nn, F, math, flex_attention, create_block_mask and device in its namespace (see tests/check_models.py)
class TransformerConfig:
    def __init__(self, vocab_size, seq_len, embed_size, head_num, layer_num, hidden_mult=4, window_size=None, ttt_layer_num=1, ttt_batch_size=32, ttt_lr=1.0):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed_size = embed_size
        self.head_num = head_num
        self.layer_num = layer_num
        self.hidden_mult = hidden_mult
        # size k of the sliding window of the attention, every token attends to the last k tokens (including itself)
        # if it's not given the window is seq_len, so in training the attention sees the full sequence
        self.window_size = window_size if window_size is not None else seq_len
        self.ttt_layer_num = ttt_layer_num # how many blocks (counted from the last one) are updated during TTT
        self.ttt_batch_size = ttt_batch_size # TTT mini-batch size b, the number of tokens per gradient step of the inner loop
        self.ttt_lr = ttt_lr # learning rate of the inner loop (eta)

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis.to(device)

def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    q_shape = [d if i == xq_.ndim - 2 or i == xq_.ndim - 1 else 1 for i, d in enumerate(xq_.shape)]
    k_shape = [d if i == xq_.ndim - 2 or i == xk_.ndim - 1 else 1 for i, d in enumerate(xk_.shape)]
    T_q = xq_.shape[-2]
    q_freqs_cis = freqs_cis[-T_q:].view(*q_shape)
    k_freqs_cis = freqs_cis.view(*k_shape)
    xq_out = torch.view_as_real(xq_ * q_freqs_cis).flatten(xq.dim() - 1)
    xk_out = torch.view_as_real(xk_ * k_freqs_cis).flatten(xq.dim() - 1)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lin_1 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_2 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_3 = nn.Linear(config.embed_size*config.hidden_mult, config.embed_size, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x, fast_weights=None):
        if fast_weights is None:
            x1 = self.lin_1(x)
            x2 = self.lin_2(x)
            x = self.silu(x1) * x2
            x = self.lin_3(x)
        else:
            # the same MLP, but with the weights that are being updated by TTT instead of our own
            # every sequence in the batch has its own copy of these weights, so they are (B, out, in)
            w_1, w_2, w_3 = fast_weights
            x1 = x @ w_1.transpose(1, 2)
            x2 = x @ w_2.transpose(1, 2)
            x = self.silu(x1) * x2
            x = x @ w_3.transpose(1, 2)
        return x

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """
    def __init__(self, config):
        super().__init__()
        self.window_size = config.window_size
        self.head_num = config.head_num
        self.head_size = config.embed_size // config.head_num
        self.query = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.key = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.value = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.o = nn.Linear(config.embed_size, config.embed_size, bias=False)
        # the kv cache holds up to window_size past tokens and we add up to window_size new tokens to it, so 2*window_size positions
        self.freqs_cis = precompute_freqs_cis(config.embed_size//config.head_num, 2*config.window_size)
        # sliding window mask: every token attends to itself and the window_size-1 tokens before it
        ones = torch.ones(2*config.window_size, 2*config.window_size)
        self.register_buffer('window', torch.tril(ones) - torch.tril(ones, -config.window_size))

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        q = self.query(x) # (B, T, C)
        k = self.key(x)   # (B, T, C)
        v = self.value(x) # (B, T, C)

        # Split into heads
        q = q.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        k = k.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        v = v.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            if k_past is not None:
                k = torch.cat((k_past, k), dim=2)
                v = torch.cat((v_past, v), dim=2)
            # only the last window_size tokens are remembered for the next call
            kv_cache = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
        T_k = k.shape[-2]
        q, k = apply_rotary_emb(q, k, self.freqs_cis[:T_k])

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) # (B, H, Tq, C/H) @ (B, H, C/H, Tk) -> (B, H, Tq, Tk)
        wei = wei * self.head_size ** -0.5 # scaled attention
        wei = wei.masked_fill(self.window[T_k-T:T_k, :T_k] == 0, float('-inf')) # (B, Tq, Tk)
        wei = F.softmax(wei, dim=-1) # (B, H, Tq, Tk)
        # apply attention to values
        out = wei @ v # (B, H, Tq, Tk) @ (B, H, Tk, C/H) -> (B, H, Tq, C/H)

        out = out.transpose(1, 2).contiguous().view(B, T, C) # (B, H, Tq, C/H) -> (B, Tq, H, C/H) -> (B, Tq, C)
        out = self.o(out)
        return out, kv_cache

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa_heads = MultiHeadAttention(config)
        self.ff_layer = FeedForward(config)
        self.sa_norm = RMSNorm(config.embed_size)
        self.ff_norm = RMSNorm(config.embed_size)
    
    def forward(self, x, kv_cache=None, fast_weights=None):
        a, kv_cache = self.sa_heads(self.sa_norm(x), kv_cache)
        h = x + a
        # in the blocks that are updated during TTT, fast_weights are the weights of ff_layer that TTT is training
        o = h + self.ff_layer(self.ff_norm(h), fast_weights)
        return o, kv_cache
    
class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_num = config.layer_num
        self.head_num = config.head_num
        self.seq_len = config.seq_len
        self.ttt_batch_size = config.ttt_batch_size
        self.ttt_lr = config.ttt_lr
        # only the last ttt_layer_num blocks are updated during TTT, this is the first one of them
        self.ttt_start = config.layer_num - config.ttt_layer_num
        # the attention has to cover the tokens of a mini-batch, since TTT only learns them after the mini-batch is over
        assert config.ttt_batch_size <= config.window_size
        # embed raw tokens to a lower dimensional embedding with embed_size
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.embed_size)
        # Language Modelling (?) Head is a standard linear layer to go from 
        # embeddings back to logits of vocab_size
        self.lm_head = nn.Linear(config.embed_size, config.vocab_size, bias=False)
        # transformer blocks
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.layer_num)])

    def init_fast_weights(self, B):
        # the weights W that TTT updates (called fast weights): the 3 weight matrices of the MLP (ff_layer) of each TTT block
        # every sequence starts from the same W_0, which are just the normal parameters of ff_layer (trained by the outer loop)
        # but then every sequence updates them in its own way, so each sequence gets its own copy: (B, out, in)
        mlps = [block.ff_layer for block in self.blocks[self.ttt_start:]]
        return [[lin.weight.repeat(B, 1, 1) for lin in (mlp.lin_1, mlp.lin_2, mlp.lin_3)] for mlp in mlps]

    def predict(self, idx, kv_cache, fast_weights):
        # this is the forward pass of the normal transformer, except that the TTT blocks use the fast weights
        # idx is a (B,T) tensor of integers
        tok_embd = self.token_embedding_table(idx) # (B,T,C)
        x = tok_embd
        # go through blocks
        new_kv_cache = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, kv_cache[i], fast_weights[i - self.ttt_start] if i >= self.ttt_start else None)
            new_kv_cache.append(cache)
        # get logits with linear layer
        logits = self.lm_head(x) # (B,T,V)
        return logits, new_kv_cache

    def ttt_step(self, idx, targets, kv_cache, fast_weights):
        # one step of the inner loop, on one mini-batch of b tokens: idx and targets are both (B,b)
        # first predict the tokens of the mini-batch with the current fast weights W_{i-1}
        def loss_fn(fast_weights):
            logits, new_kv_cache = self.predict(idx, kv_cache, fast_weights)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').mean(dim=1) # (B,) one loss for each sequence
            # the loss of a sequence only depends on its own copy of W, so the gradient of the sum gives each copy its own gradient
            return loss.sum(), (logits, new_kv_cache)
        # then take a step of gradient descent on that loss: W_i = W_{i-1} - lr * gradient
        # torch.func.grad gives us the gradient as a normal differentiable function of W_{i-1} and all the other parameters,
        # so in training loss.backward() can go through this step too (gradients of gradients). it also works inside torch.no_grad()
        grads, (logits, kv_cache) = torch.func.grad(loss_fn, has_aux=True)(fast_weights)
        # clip the gradient of each sequence to a norm of 1. this is not in the paper but the official code does it,
        # and without it the inner loop blows up here (with a learning rate of 1)
        norm = torch.sqrt(sum(torch.linalg.vector_norm(g, dim=(1, 2))**2 for gs in grads for g in gs)) # (B,)
        lr = (self.ttt_lr / norm.clamp(min=1)).view(-1, 1, 1) # (B,1,1) learning rate of each sequence, with the clipping folded in
        fast_weights = [[w - lr * g for w, g in zip(ws, gs)] for ws, gs in zip(fast_weights, grads)]
        return logits, kv_cache, fast_weights

    def forward(self, idx, targets):
        B, T = idx.shape
        b = self.ttt_batch_size
        assert T % b == 0
        # idx and targets are both (B,T) tensor of integers
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # inner loop: go through the sequence one mini-batch of b tokens at a time
        # every mini-batch is predicted with the weights that were trained on all the mini-batches before it
        logits = []
        for t in range(0, T, b):
            logits_t, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], targets[:, t:t+b], kv_cache, fast_weights)
            logits.append(logits_t)
        logits = torch.cat(logits, dim=1) # (B,T,V)

        # every token was predicted before TTT trained on it, so this loss is the test loss of TTT
        # and it's also our training loss (outer loop), which is what makes it end-to-end
        B, T, V = logits.shape
        logits = logits.view(B*T, V)
        targets = targets.view(B*T)
        loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1):
        B, T = idx.shape
        b = self.ttt_batch_size
        # initialize key-value cache and fast weights
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # idx is (B, T) array of indices in the current context
        # t is the number of tokens that TTT has trained on. these tokens are in the fast weights and in the kv cache
        t = 0
        for _ in range(max_new_tokens):
            # TTT: take a gradient step whenever there is a full mini-batch of b new tokens (we also need the token after each one as its target)
            # the first time this goes through the prompt, after that it happens every time we have decoded b more tokens
            while t + b < idx.shape[1]:
                _, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], idx[:, t+1:t+b+1], kv_cache, fast_weights)
                t += b
            # get the predictions, we only need to pass the tokens that are not in the kv cache
            logits, _ = self.predict(idx[:, t:], kv_cache, fast_weights)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply temperature
            logits = logits / temperature if temperature > 0 else logits
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) if temperature > 0 else torch.argmax(probs, dim=-1, keepdim=True) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
